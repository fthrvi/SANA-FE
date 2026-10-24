// Fast regression for the LIF fixed-point dispatch and every format knob.

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "attribute.hpp"
#include "pipeline.hpp"

extern "C" sanafe::PipelineUnit *create_LIFSoma();

namespace
{
constexpr int timesteps = 200;
constexpr int neurons = 4;

template <typename T> sanafe::ModelAttribute attribute(T value)
{
    sanafe::ModelAttribute result{};
    result.value = value;
    return result;
}

struct Configuration
{
    std::string arithmetic{"fixed"};
    int state_bits{32};
    int state_int_bits{4};
    int param_bits{24};
    int alpha_int_bits{0};
    int bias_int_bits{2};
};

std::vector<uint8_t> run(const Configuration &config)
{
    std::unique_ptr<sanafe::PipelineUnit> unit(create_LIFSoma());
    unit->set_attribute_hw("arithmetic", attribute(config.arithmetic));
    unit->set_attribute_hw("state_bits", attribute(config.state_bits));
    unit->set_attribute_hw(
            "state_int_bits", attribute(config.state_int_bits));
    unit->set_attribute_hw("param_bits", attribute(config.param_bits));
    unit->set_attribute_hw(
            "alpha_int_bits", attribute(config.alpha_int_bits));
    unit->set_attribute_hw(
            "bias_int_bits", attribute(config.bias_int_bits));

    const double alpha[neurons] = {0.83, 0.87, 0.91, 0.95};
    const double bias[neurons] = {-0.37, 0.13, 0.57, 1.23};
    for (int neuron = 0; neuron < neurons; neuron++)
    {
        unit->set_attribute_neuron(
                neuron, "alpha", attribute(alpha[neuron]));
        unit->set_attribute_neuron(neuron, "bias", attribute(bias[neuron]));
    }
    unit->reset();

    std::vector<uint8_t> spikes(timesteps * neurons, 0U);
    for (int timestep = 0; timestep < timesteps; timestep++)
    {
        for (int neuron = 0; neuron < neurons; neuron++)
        {
            const double current = 0.5 +
                    2.0 * std::sin(0.37 * timestep + 1.11 * neuron) +
                    0.6 * std::cos(0.13 * timestep - 0.71 * neuron);
            const auto result = unit->update(
                    neuron, std::optional<double>{current}, timestep);
            spikes[timestep * neurons + neuron] =
                    result.status == sanafe::fired ? 1U : 0U;
        }
    }
    return spikes;
}

bool require_difference(const std::vector<uint8_t> &baseline,
        const std::vector<uint8_t> &candidate, const std::string &name)
{
    size_t differences = 0;
    for (size_t index = 0; index < baseline.size(); index++)
    {
        differences += baseline[index] != candidate[index] ? 1UL : 0UL;
    }
    if (differences != 0UL)
    {
        std::cout << name << ": " << differences << " spike differences\n";
        return true;
    }
    std::cerr << "LIF gate-fix regression: " << name
              << " had no effect; fixed mode or its format knob was ignored\n";
    return false;
}
} // namespace

int main()
{
    Configuration double_config{};
    double_config.arithmetic = "double";
    const auto double_spikes = run(double_config);
    const auto generous_fixed = run(Configuration{});

    Configuration state_width{};
    state_width.state_bits = 6;
    Configuration parameter_width{};
    parameter_width.param_bits = 5;
    Configuration state_integer{};
    state_integer.state_int_bits = 0;
    Configuration alpha_integer{};
    alpha_integer.alpha_int_bits = 12;
    Configuration bias_integer{};
    bias_integer.bias_int_bits = 16;

    bool passed = true;
    passed = require_difference(
                     double_spikes, run(state_width), "low-bit fixed vs double") &&
            passed;
    passed = require_difference(generous_fixed, run(state_width), "state_bits") &&
            passed;
    passed = require_difference(
                     generous_fixed, run(parameter_width), "param_bits") &&
            passed;
    passed = require_difference(
                     generous_fixed, run(state_integer), "state_int_bits") &&
            passed;
    passed = require_difference(
                     generous_fixed, run(alpha_integer), "alpha_int_bits") &&
            passed;
    passed = require_difference(
                     generous_fixed, run(bias_integer), "bias_int_bits") &&
            passed;
    return passed ? 0 : 1;
}
