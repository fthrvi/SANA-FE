#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "arch.hpp"
#include "attribute.hpp"
#include "core.hpp"
#include "mapped.hpp"
#include "models.hpp"
#include "network.hpp"
#include "pipeline.hpp"

namespace
{
sanafe::ModelAttribute int_attribute(const int value)
{
    sanafe::ModelAttribute attribute;
    attribute.value = value;
    return attribute;
}

sanafe::ModelAttribute double_attribute(const double value)
{
    sanafe::ModelAttribute attribute;
    attribute.value = value;
    return attribute;
}

sanafe::PipelineUnitConfiguration pipeline_unit(
        const std::string &name, const std::string &model,
        const sanafe::HardwareBitfield implemented,
        const std::map<std::string, sanafe::ModelAttribute> &attributes = {})
{
    sanafe::ModelInfo info;
    info.name = model;
    info.model_attributes = attributes;
    sanafe::PipelineUnitConfiguration unit(info, name);
    unit.implements_synapse =
            static_cast<bool>(implemented & sanafe::implements_synapse);
    unit.implements_dendrite =
            static_cast<bool>(implemented & sanafe::implements_dendrite);
    unit.implements_soma =
            static_cast<bool>(implemented & sanafe::implements_soma);
    return unit;
}

std::unique_ptr<sanafe::Core> make_memory_core(const size_t budget,
        const sanafe::CoreMemoryMode mode, const int neuron_bits,
        const int weight_bits = 8)
{
    sanafe::CorePipelineConfiguration pipeline;
    pipeline.max_neurons_supported = 1024UL;
    pipeline.memory_bits = budget;
    pipeline.memory_mode = mode;
    const sanafe::CoreAddress address{0UL, 0UL, 7UL};
    const sanafe::CoreConfiguration configuration(
            "memory_core", address, pipeline);
    auto core = std::make_unique<sanafe::Core>(configuration);

    core->create_pipeline_unit(pipeline_unit("synapse", "current_based",
            sanafe::implements_synapse,
            {{"weight_bits", int_attribute(weight_bits)}}));
    core->create_pipeline_unit(pipeline_unit(
            "dendrite", "accumulator", sanafe::implements_dendrite));
    core->create_pipeline_unit(pipeline_unit("soma", "leaky_integrate_fire",
            sanafe::implements_soma,
            {{"neuron_bits", int_attribute(neuron_bits)}}));
    core->create_axon_out(
            sanafe::AxonOutConfiguration(sanafe::AxonOutPowerMetrics{}, "out"));
    return core;
}
}

TEST(MemoryAwareCoreTest, CapacityMatchesPinnedAnalyticModelMatrix)
{
    const std::array<std::pair<const char *, size_t>, 4> neuron_types{{
            {"LIF", 49UL},
            {"adLIF", 109UL},
            {"SiLIF", 109UL},
            {"C-SiLIF", 97UL},
    }};
    const std::map<std::tuple<int, std::string, std::string>, size_t> expected{
            {{49, "split", "LIF"}, 1024UL},
            {{49, "split", "adLIF"}, 460UL},
            {{49, "split", "SiLIF"}, 460UL},
            {{49, "split", "C-SiLIF"}, 517UL},
            {{49, "unified", "LIF"}, 1024UL},
            {{49, "unified", "adLIF"}, 1024UL},
            {{49, "unified", "SiLIF"}, 1024UL},
            {{49, "unified", "C-SiLIF"}, 1024UL},
            {{64, "split", "LIF"}, 1024UL},
            {{64, "split", "adLIF"}, 601UL},
            {{64, "split", "SiLIF"}, 601UL},
            {{64, "split", "C-SiLIF"}, 675UL},
            {{64, "unified", "LIF"}, 1024UL},
            {{64, "unified", "adLIF"}, 1024UL},
            {{64, "unified", "SiLIF"}, 1024UL},
            {{64, "unified", "C-SiLIF"}, 1024UL},
    };

    constexpr size_t fan_in = 140UL;
    constexpr size_t weight_bits = 8UL;
    for (const int calibration : {49, 64})
    {
        const size_t budget = static_cast<size_t>(calibration) * 1024UL;
        for (const auto &[name, bits] : neuron_types)
        {
            for (const std::string mode : {"split", "unified"})
            {
                constexpr size_t unified_budget = 192UL * 1024UL * 8UL;
                const size_t selected_budget =
                        mode == "unified" ? unified_budget : budget;
                const size_t synapse_bits =
                        mode == "unified" ? fan_in * weight_bits : 0UL;
                EXPECT_EQ(sanafe::memory_limited_neurons_per_core(
                                  selected_budget, 1024UL, bits, synapse_bits),
                        expected.at({calibration, mode, name}))
                        << calibration << "-bit " << mode << ' ' << name;
            }
        }
    }
}

TEST(MemoryAwareCoreTest, WeightWidthMutationOnlyChangesUnifiedCapacity)
{
    constexpr size_t budget = 65536UL;
    constexpr size_t fan_in = 128UL;
    constexpr size_t neurons = 2048UL;
    const size_t split8 = sanafe::memory_limited_neurons_per_core(
            budget, neurons, 64UL, 0UL);
    const size_t split16 = sanafe::memory_limited_neurons_per_core(
            budget, neurons, 64UL, 0UL);
    const size_t unified8 = sanafe::memory_limited_neurons_per_core(
            budget, neurons, 0UL, fan_in * 8UL);
    const size_t unified16 = sanafe::memory_limited_neurons_per_core(
            budget, neurons, 0UL, fan_in * 16UL);

    EXPECT_EQ(split8, split16);
    EXPECT_EQ(unified8, 2UL * unified16);
    EXPECT_EQ(static_cast<size_t>(std::ceil(
                      static_cast<double>(neurons) / unified16)),
            2UL * static_cast<size_t>(std::ceil(
                          static_cast<double>(neurons) / unified8)));
}

TEST(MemoryAwareCoreTest, OverflowNamesCoreBudgetAndCharge)
{
    auto core = make_memory_core(98UL, sanafe::CoreMemoryMode::split, 49);
    sanafe::SpikingNetwork network("overflow");
    sanafe::NeuronConfiguration neuron_configuration;
    auto &group = network.create_neuron_group(
            "neurons", 3UL, neuron_configuration);

    core->map_neuron(group.neurons.at(0), 0UL);
    core->map_neuron(group.neurons.at(1), 1UL);
    try
    {
        core->map_neuron(group.neurons.at(2), 2UL);
        FAIL() << "Expected memory budget overflow";
    }
    catch (const sanafe::HardwareMappingError &error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("memory_core"), std::string::npos);
        EXPECT_NE(message.find("budget=98 bits"), std::string::npos);
        EXPECT_NE(message.find("charge=49 bits"), std::string::npos);
        EXPECT_NE(message.find("memory limit bound"), std::string::npos);
    }
}

TEST(MemoryAwareCoreTest, UnifiedMappingUsesWeightBitsButSplitDoesNot)
{
    sanafe::SpikingNetwork network("weight_width");
    sanafe::NeuronConfiguration neuron_configuration;
    auto &group = network.create_neuron_group(
            "neurons", 2UL, neuron_configuration);
    const std::vector<std::string> five_inputs(5UL, "synapse");

    auto unified8 =
            make_memory_core(100UL, sanafe::CoreMemoryMode::unified, 10, 8);
    EXPECT_NO_THROW(unified8->map_neuron(
            group.neurons.at(0), 0UL, five_inputs));
    EXPECT_NO_THROW(unified8->map_neuron(
            group.neurons.at(1), 1UL, five_inputs));

    auto unified16 =
            make_memory_core(100UL, sanafe::CoreMemoryMode::unified, 10, 16);
    EXPECT_NO_THROW(unified16->map_neuron(
            group.neurons.at(0), 0UL, five_inputs));
    EXPECT_THROW(unified16->map_neuron(
                         group.neurons.at(1), 1UL, five_inputs),
            sanafe::HardwareMappingError);

    auto split16 =
            make_memory_core(20UL, sanafe::CoreMemoryMode::split, 10, 16);
    EXPECT_NO_THROW(
            split16->map_neuron(group.neurons.at(0), 0UL, five_inputs));
    EXPECT_NO_THROW(
            split16->map_neuron(group.neurons.at(1), 1UL, five_inputs));
}

TEST(MemoryAwareCoreTest, LifCalibrationReproducesStockEnergyExactly)
{
    constexpr double stock_access = 51.2e-12;
    constexpr double stock_update = 21.6e-12;
    sanafe::ModelInfo info;
    info.name = "leaky_integrate_fire";
    info.model_attributes = {
            {"energy_access_neuron", double_attribute(0.0)},
            {"energy_update_neuron", double_attribute(0.0)},
            {"energy_spike_out", double_attribute(69.3e-12)},
            {"neuron_bits", int_attribute(49)},
            {"n_update_ops", int_attribute(1)},
            {"energy_access_per_bit", double_attribute(stock_access / 49.0)},
            {"energy_update_per_op", double_attribute(stock_update)},
    };
    sanafe::LoihiLifModel soma;
    soma.set_attributes_hw("lif", info);

    EXPECT_DOUBLE_EQ(soma.get_soma_access_energy(), stock_access);
    EXPECT_DOUBLE_EQ(soma.get_soma_update_energy(), stock_update);
}
