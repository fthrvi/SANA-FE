#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "arch.hpp"
#include "attribute.hpp"
#include "chip.hpp"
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
        const int weight_bits = 8, const size_t max_neurons = 1024UL)
{
    sanafe::CorePipelineConfiguration pipeline;
    pipeline.max_neurons_supported = max_neurons;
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

size_t mapped_capacity(const size_t budget, const sanafe::CoreMemoryMode mode,
        const int neuron_bits, const int weight_bits, const size_t fan_in,
        const size_t max_neurons = 1024UL)
{
    auto core = make_memory_core(
            budget, mode, neuron_bits, weight_bits, max_neurons);
    sanafe::SpikingNetwork network("capacity");
    auto &group = network.create_neuron_group(
            "neurons", max_neurons + 1UL, {});
    const std::vector<std::string> incoming(fan_in, "synapse");

    for (size_t i = 0UL; i < group.neurons.size(); ++i)
    {
        try
        {
            core->map_neuron(group.neurons.at(i), i, incoming);
        }
        catch (const sanafe::HardwareMappingError &)
        {
            return i;
        }
    }
    return group.neurons.size();
}

void add_test_units(sanafe::CoreConfiguration &core)
{
    core.pipeline_hw.push_back(pipeline_unit("narrow", "current_based",
            sanafe::implements_synapse, {{"weight_bits", int_attribute(8)}}));
    core.pipeline_hw.push_back(pipeline_unit("wide", "current_based",
            sanafe::implements_synapse,
            {{"weight_bits", int_attribute(16)}}));
    core.pipeline_hw.push_back(pipeline_unit(
            "dendrite", "accumulator", sanafe::implements_dendrite));
    core.pipeline_hw.push_back(pipeline_unit("input", "input",
            sanafe::implements_soma, {{"neuron_bits", int_attribute(1)}}));
    core.pipeline_hw.push_back(pipeline_unit("soma", "leaky_integrate_fire",
            sanafe::implements_soma, {{"neuron_bits", int_attribute(10)}}));
    core.create_axon_in("in", {});
    core.create_axon_out("out", {});
}

sanafe::Architecture make_chip_arch(
        const std::vector<std::optional<size_t>> &budgets)
{
    sanafe::Architecture arch("memory_test", {});
    arch.create_tile("tile", {});
    for (size_t i = 0UL; i < budgets.size(); ++i)
    {
        sanafe::CorePipelineConfiguration pipeline;
        pipeline.memory_bits = budgets.at(i);
        pipeline.memory_mode = sanafe::CoreMemoryMode::unified;
        auto &core = arch.create_core(
                "core" + std::to_string(i), 0UL, pipeline);
        add_test_units(core);
    }
    return arch;
}

sanafe::NeuronConfiguration neuron_config(
        const std::string &soma, const std::string &synapse = "")
{
    sanafe::NeuronConfiguration config;
    config.soma_hw_name = soma;
    if (!synapse.empty())
    {
        config.default_synapse_hw_name = synapse;
    }
    return config;
}

void populate_wide_synapse_network(
        sanafe::Architecture &arch, sanafe::SpikingNetwork &network)
{
    auto &source = network.create_neuron_group(
            "source", 1UL, neuron_config("input"));
    auto &target = network.create_neuron_group(
            "target", 1UL, neuron_config("soma", "wide"));
    source.neurons.at(0).connect_to_neuron(target.neurons.at(0));
    source.map_to_core(arch.tiles.at(0).cores.at(0));
    target.map_to_core(arch.tiles.at(0).cores.at(0));
}
}

TEST(MemoryAwareCoreTest, CapacityMatchesPinnedAnalyticModelMatrix)
{
    const std::array<std::pair<const char *, int>, 4> neuron_types{{
            {"LIF", 49},
            {"adLIF", 109},
            {"SiLIF", 109},
            {"C-SiLIF", 97},
    }};
    const std::map<std::tuple<int, std::string, size_t, std::string>, size_t>
            expected{
                    {{49, "split", 140UL, "LIF"}, 1024UL},
                    {{49, "split", 140UL, "adLIF"}, 460UL},
                    {{49, "split", 140UL, "SiLIF"}, 460UL},
                    {{49, "split", 140UL, "C-SiLIF"}, 517UL},
                    {{64, "split", 140UL, "LIF"}, 1024UL},
                    {{64, "split", 140UL, "adLIF"}, 601UL},
                    {{64, "split", 140UL, "SiLIF"}, 601UL},
                    {{64, "split", 140UL, "C-SiLIF"}, 675UL},
                    {{49, "unified", 140UL, "LIF"}, 1024UL},
                    {{49, "unified", 140UL, "adLIF"}, 1024UL},
                    {{49, "unified", 140UL, "SiLIF"}, 1024UL},
                    {{49, "unified", 140UL, "C-SiLIF"}, 1024UL},
                    {{64, "unified", 140UL, "LIF"}, 1024UL},
                    {{64, "unified", 140UL, "adLIF"}, 1024UL},
                    {{64, "unified", 140UL, "SiLIF"}, 1024UL},
                    {{64, "unified", 140UL, "C-SiLIF"}, 1024UL},
                    {{49, "unified", 700UL, "LIF"}, 278UL},
                    {{49, "unified", 700UL, "adLIF"}, 275UL},
                    {{49, "unified", 700UL, "SiLIF"}, 275UL},
                    {{49, "unified", 700UL, "C-SiLIF"}, 276UL},
                    {{64, "unified", 700UL, "LIF"}, 278UL},
                    {{64, "unified", 700UL, "adLIF"}, 275UL},
                    {{64, "unified", 700UL, "SiLIF"}, 275UL},
                    {{64, "unified", 700UL, "C-SiLIF"}, 276UL},
            };

    for (const int calibration : {49, 64})
    {
        for (const auto &[name, bits] : neuron_types)
        {
            for (const auto &[mode_name, fan_in] :
                    {std::pair{"split", 140UL},
                            std::pair{"unified", 140UL},
                            std::pair{"unified", 700UL}})
            {
                const auto mode = mode_name == std::string("split") ?
                        sanafe::CoreMemoryMode::split :
                        sanafe::CoreMemoryMode::unified;
                const size_t budget = mode == sanafe::CoreMemoryMode::split ?
                        static_cast<size_t>(calibration) * 1024UL :
                        192UL * 1024UL * 8UL;
                EXPECT_EQ(mapped_capacity(budget, mode, bits, 8, fan_in),
                        expected.at({calibration, mode_name, fan_in, name}))
                        << calibration << "-bit " << mode_name << " fan-in "
                        << fan_in << ' ' << name;
            }
        }
    }
}

TEST(MemoryAwareCoreTest, WeightWidthMutationOnlyChangesUnifiedCapacity)
{
    constexpr size_t budget = 65536UL;
    constexpr size_t fan_in = 128UL;
    EXPECT_EQ(mapped_capacity(
                      budget, sanafe::CoreMemoryMode::split, 64, 8, fan_in),
            1024UL);
    EXPECT_EQ(mapped_capacity(
                      budget, sanafe::CoreMemoryMode::split, 64, 16, fan_in),
            1024UL);
    EXPECT_EQ(mapped_capacity(
                      budget, sanafe::CoreMemoryMode::unified, 64, 8, fan_in),
            60UL);
    EXPECT_EQ(mapped_capacity(
                      budget, sanafe::CoreMemoryMode::unified, 64, 16, fan_in),
            31UL);
}

TEST(MemoryAwareCoreTest, OverflowNamesCoreBudgetAndCharge)
{
    auto core = make_memory_core(98UL, sanafe::CoreMemoryMode::split, 49);
    sanafe::SpikingNetwork network("overflow");
    auto &group = network.create_neuron_group("neurons", 3UL, {});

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

TEST(MemoryAwareCoreTest, SingleNeuronLargerThanBudgetIsRejected)
{
    auto core = make_memory_core(48UL, sanafe::CoreMemoryMode::split, 49);
    sanafe::SpikingNetwork network("oversized");
    auto &group = network.create_neuron_group("neurons", 1UL, {});
    EXPECT_THROW(core->map_neuron(group.neurons.at(0), 0UL),
            sanafe::HardwareMappingError);
    EXPECT_EQ(core->memory_bits_used, 0UL);
}

TEST(MemoryAwareCoreTest, CountCapRejectsFirstNeuronPastBoundary)
{
    auto core = make_memory_core(
            1000UL, sanafe::CoreMemoryMode::split, 1, 8, 2UL);
    sanafe::SpikingNetwork network("count_cap");
    auto &group = network.create_neuron_group("neurons", 3UL, {});
    EXPECT_NO_THROW(core->map_neuron(group.neurons.at(0), 0UL));
    EXPECT_NO_THROW(core->map_neuron(group.neurons.at(1), 1UL));
    EXPECT_THROW(core->map_neuron(group.neurons.at(2), 2UL),
            sanafe::HardwareMappingError);
}

TEST(MemoryAwareCoreTest, FanInExactlyFillsBudgetWithExplicitWideSynapse)
{
    auto arch = make_chip_arch({27UL});
    sanafe::SpikingNetwork network("named_synapse");
    populate_wide_synapse_network(arch, network);

    sanafe::SpikingChip chip(arch);
    ASSERT_NO_THROW(chip.load(network));
    EXPECT_EQ(chip.cores().at(0).get().memory_bits_used, 27UL);
}

TEST(MemoryAwareCoreTest, FanInRejectsOneBitSmallerBudgetWithChargeDetails)
{
    auto arch = make_chip_arch({26UL});
    sanafe::SpikingNetwork network("named_synapse_overflow");
    populate_wide_synapse_network(arch, network);

    sanafe::SpikingChip chip(arch);
    try
    {
        chip.load(network);
        FAIL() << "Expected the wide synapse charge to exceed the budget";
    }
    catch (const sanafe::HardwareMappingError &error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("core0"), std::string::npos);
        EXPECT_NE(message.find("budget=26 bits"), std::string::npos);
        EXPECT_NE(message.find("used=1 bits"), std::string::npos);
        EXPECT_NE(message.find("charge=26 bits"), std::string::npos);
        EXPECT_NE(message.find("mode=unified"), std::string::npos);
    }
}

TEST(MemoryAwareCoreTest, FanInIsCreditedToActualPostNeuron)
{
    auto arch = make_chip_arch({std::nullopt, 10UL});
    sanafe::SpikingNetwork network("fanin_destination");
    auto &source = network.create_neuron_group(
            "source", 1UL, neuron_config("input"));
    auto &target = network.create_neuron_group(
            "target", 2UL, neuron_config("soma", "wide"));
    source.neurons.at(0).connect_to_neuron(target.neurons.at(1));
    source.map_to_core(arch.tiles.at(0).cores.at(0));
    target.neurons.at(0).map_to_core(arch.tiles.at(0).cores.at(0));
    target.neurons.at(1).map_to_core(arch.tiles.at(0).cores.at(1));

    sanafe::SpikingChip chip(arch);
    EXPECT_THROW(chip.load(network), sanafe::HardwareMappingError);
}

TEST(MemoryAwareCoreTest, ReloadResetsMemoryAccounting)
{
    auto arch = make_chip_arch({10UL});
    sanafe::SpikingNetwork network("reload");
    auto &group = network.create_neuron_group(
            "target", 1UL, neuron_config("soma"));
    group.map_to_core(arch.tiles.at(0).cores.at(0));

    sanafe::SpikingChip chip(arch);
    ASSERT_NO_THROW(chip.load(network));
    EXPECT_EQ(chip.cores().at(0).get().memory_bits_used, 10UL);
    ASSERT_NO_THROW(chip.load(network));
    EXPECT_EQ(chip.cores().at(0).get().memory_bits_used, 10UL);
}

TEST(MemoryAwareCoreTest, RealYamlUnifiedLifCapacityIs278PerCore)
{
    const std::filesystem::path root(SANAFE_ROOT_PATH);
    auto arch = sanafe::load_arch(
            root / "tests/data/p3_memory_arch.yaml");
    auto network = sanafe::load_net(
            root / "tests/data/p3_unified_fanin700.yaml", arch);
    sanafe::SpikingChip chip(arch);

    try
    {
        chip.load(network);
        FAIL() << "Expected the 279th LIF neuron to exceed unified memory";
    }
    catch (const sanafe::HardwareMappingError &error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("unified[0]"), std::string::npos);
        EXPECT_NE(message.find("budget=1572864 bits"), std::string::npos);
        EXPECT_NE(message.find("used=1570422 bits"), std::string::npos);
        EXPECT_NE(message.find("charge=5649 bits"), std::string::npos);
        EXPECT_NE(message.find("mode=unified"), std::string::npos);
    }

    EXPECT_EQ(chip.cores().at(1).get().neurons.size(), 278UL);
    EXPECT_EQ(chip.cores().at(1).get().memory_bits_used, 1570422UL);
}

TEST(MemoryAwareCoreTest, RealYamlSplit49BitRowMaps1024LifNeurons)
{
    const std::filesystem::path root(SANAFE_ROOT_PATH);
    auto arch = sanafe::load_arch(
            root / "tests/data/p3_memory_arch.yaml");
    auto network = sanafe::load_net(
            root / "tests/data/p3_split49_fanin140.yaml", arch);
    sanafe::SpikingChip chip(arch);

    ASSERT_NO_THROW(chip.load(network));
    EXPECT_EQ(chip.cores().at(2).get().neurons.size(), 1024UL);
    EXPECT_EQ(chip.cores().at(2).get().memory_bits_used, 50176UL);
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

TEST(MemoryAwareCoreTest, UpdateEnergyScalesByOperationCount)
{
    constexpr double energy_per_op = 7.2e-12;
    sanafe::ModelInfo info;
    info.name = "leaky_integrate_fire";
    info.model_attributes = {
            {"energy_access_neuron", double_attribute(0.0)},
            {"energy_update_neuron", double_attribute(0.0)},
            {"energy_spike_out", double_attribute(0.0)},
            {"n_update_ops", int_attribute(3)},
            {"energy_update_per_op", double_attribute(energy_per_op)},
    };
    sanafe::LoihiLifModel soma;
    soma.set_attributes_hw("lif", info);
    EXPECT_DOUBLE_EQ(soma.get_soma_update_energy(), 3.0 * energy_per_op);
}

TEST(MemoryAwareCoreTest, ScaledEnergyRequiresLegacyTriplet)
{
    sanafe::ModelInfo info;
    info.name = "leaky_integrate_fire";
    info.model_attributes = {
            {"neuron_bits", int_attribute(49)},
            {"energy_access_per_bit", double_attribute(1.0e-12)},
    };
    sanafe::LoihiLifModel soma;
    try
    {
        soma.set_attributes_hw("lif", info);
        FAIL() << "Expected incomplete energy configuration to be rejected";
    }
    catch (const std::invalid_argument &error)
    {
        EXPECT_NE(std::string(error.what()).find("legacy soma energy triplet"),
                std::string::npos);
    }
}
