// Copyright (c) 2026 - The University of Texas at Austin
// SPDX-License-Identifier: MIT
//
// SANA-FE plug-in models used to reproduce the C-SiLIF SHD network.  The
// companion input and synapse models preserve a graded SHD bin as one network
// event: GradedInput publishes the value for the current step and
// CSiLIFSynapse multiplies its weight by that value when the event arrives.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "attribute.hpp"
#include "mapped.hpp"
#include "pipeline.hpp"

namespace
{
// Input neurons are mapped before hidden neurons by export_snn.py.  Their
// global neuron IDs therefore equal their addresses in the shared input unit.
std::vector<double> current_grades;

double attribute_as_double(const sanafe::ModelAttribute &param)
{
    if (std::holds_alternative<std::string>(param.value))
    {
        return std::stod(static_cast<std::string>(param));
    }
    return static_cast<double>(param);
}

int64_t round_divide_away_from_zero(const int64_t numerator,
        const int64_t denominator)
{
    const bool negative = numerator < 0;
    const uint64_t magnitude = negative ?
            static_cast<uint64_t>(-(numerator + 1)) + 1U :
            static_cast<uint64_t>(numerator);
    const uint64_t rounded =
            (magnitude + static_cast<uint64_t>(denominator / 2)) /
            static_cast<uint64_t>(denominator);
    return negative ? -static_cast<int64_t>(rounded) :
                      static_cast<int64_t>(rounded);
}

struct FixedFormat
{
    int bits{24};
    int fractional_bits{22};
    int64_t scale{1LL << 22};
    int64_t minimum{-(1LL << 23)};
    int64_t maximum{(1LL << 23) - 1LL};

    void configure(const int requested_bits)
    {
        if (requested_bits < 3 || requested_bits > 30)
        {
            throw std::invalid_argument(
                    "Fixed-point widths must be in the range [3, 30]");
        }
        bits = requested_bits;
        fractional_bits = bits - 2;
        scale = 1LL << fractional_bits;
        minimum = -(1LL << (bits - 1));
        maximum = (1LL << (bits - 1)) - 1LL;
    }

    int64_t saturate(const int64_t value) const
    {
        return std::clamp(value, minimum, maximum);
    }

    int64_t quantize(const double value) const
    {
        const long double scaled =
                static_cast<long double>(value) * scale;
        if (scaled >= static_cast<long double>(maximum))
        {
            return maximum;
        }
        if (scaled <= static_cast<long double>(minimum))
        {
            return minimum;
        }
        return saturate(static_cast<int64_t>(std::llround(scaled)));
    }

    double dequantize(const int64_t value) const
    {
        return static_cast<double>(value) / static_cast<double>(scale);
    }
};
} // namespace

class GradedInput : public sanafe::SomaUnit
{
public:
    GradedInput()
    {
        register_attributes(
                std::unordered_map<std::string, std::string>{{"values",
                        "Per-timestep graded values; zero means no event."}});
    }

    void set_attribute_hw(const std::string & /*attribute_name*/,
            const sanafe::ModelAttribute & /*param*/) override
    {
    }

    void set_attribute_neuron(const size_t neuron_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_neuron(neuron_address);
        if (attribute_name == "values")
        {
            values.at(neuron_address) =
                    static_cast<std::vector<double>>(param);
            positions.at(neuron_address) = 0UL;
        }
    }

    sanafe::PipelineResult update(const size_t neuron_address,
            const std::optional<double> current_in,
            const long int /*timestep*/) override
    {
        if (current_in.value_or(0.0) != 0.0)
        {
            throw std::runtime_error(
                    "GradedInput cannot accept incoming current");
        }
        ensure_neuron(neuron_address);
        const size_t position = positions.at(neuron_address);
        const auto &trace = values.at(neuron_address);
        const double grade = position < trace.size() ? trace.at(position) : 0.0;
        positions.at(neuron_address)++;
        current_grades.at(neuron_address) = grade;

        sanafe::PipelineResult output{};
        output.status = grade != 0.0 ? sanafe::fired : sanafe::idle;
        return output;
    }

    void reset() override
    {
        std::fill(positions.begin(), positions.end(), 0UL);
        std::fill(current_grades.begin(), current_grades.end(), 0.0);
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        return current_grades.at(neuron_address);
    }

private:
    std::vector<std::vector<double>> values;
    std::vector<size_t> positions;

    void ensure_neuron(const size_t neuron_address)
    {
        const size_t required = neuron_address + 1UL;
        if (values.size() < required)
        {
            values.resize(required);
            positions.resize(required, 0UL);
        }
        if (current_grades.size() < required)
        {
            current_grades.resize(required, 0.0);
        }
    }
};

class CSiLIFSynapse : public sanafe::SynapseUnit
{
public:
    CSiLIFSynapse()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"w", "Stored synaptic weight."},
                {"weight", "Stored synaptic weight."},
                {"graded", "Multiply by the current GradedInput value."}});
    }

    void set_attribute_hw(const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        if (attribute_name == "graded")
        {
            graded = static_cast<bool>(param);
        }
    }

    void set_attribute_edge(const size_t synapse_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_synapse(synapse_address);
        if (attribute_name == "w" || attribute_name == "weight")
        {
            weights.at(synapse_address) = attribute_as_double(param);
        }
    }

    void track_connection(const size_t synapse_address,
            const size_t src_neuron_id,
            const size_t /*dest_neuron_id*/) override
    {
        ensure_synapse(synapse_address);
        source_ids.at(synapse_address) = src_neuron_id;
    }

    sanafe::PipelineResult update(const size_t synapse_address,
            const bool read, const long int /*timestep*/) override
    {
        sanafe::PipelineResult output{};
        if (!read)
        {
            output.current = 0.0;
            return output;
        }
        ensure_synapse(synapse_address);
        double grade = 1.0;
        if (graded)
        {
            const size_t source = source_ids.at(synapse_address);
            grade = source < current_grades.size() ?
                    current_grades.at(source) : 0.0;
        }
        output.current = weights.at(synapse_address) * grade;
        return output;
    }

    void reset() override {}

private:
    bool graded{false};
    std::vector<double> weights;
    std::vector<size_t> source_ids;

    void ensure_synapse(const size_t synapse_address)
    {
        const size_t required = synapse_address + 1UL;
        if (weights.size() < required)
        {
            weights.resize(required, 0.0);
            source_ids.resize(required, 0UL);
        }
    }
};

class CSiLIF : public sanafe::SomaUnit
{
public:
    CSiLIF()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"alpha_real", "Real component of derived discrete alpha."},
                {"alpha_imag", "Imaginary component of derived discrete alpha."},
                {"b", "Input multiplier."},
                {"bias", "BatchNorm-folded additive input bias."},
                {"start_delay", "Local simulator steps before the first model step."},
                {"arithmetic", "Arithmetic mode: double or fixed."},
                {"state_bits", "Signed fixed-point state width."},
                {"param_bits", "Signed fixed-point parameter width."},
        });
    }

    void set_attribute_hw(const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        if (attribute_name == "arithmetic")
        {
            arithmetic = static_cast<std::string>(param);
            if (arithmetic != "double" && arithmetic != "fixed")
            {
                throw std::invalid_argument(
                        "CSiLIF arithmetic must be 'double' or 'fixed'");
            }
        }
        else if (attribute_name == "state_bits")
        {
            state_format.configure(static_cast<int>(param));
        }
        else if (attribute_name == "param_bits")
        {
            param_format.configure(static_cast<int>(param));
        }
    }

    void set_attribute_neuron(const size_t neuron_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_neuron(neuron_address);
        Neuron &neuron = neurons.at(neuron_address);
        if (attribute_name == "alpha_real")
        {
            neuron.alpha_real = attribute_as_double(param);
        }
        else if (attribute_name == "alpha_imag")
        {
            neuron.alpha_imag = attribute_as_double(param);
        }
        else if (attribute_name == "b")
        {
            neuron.b = attribute_as_double(param);
        }
        else if (attribute_name == "bias")
        {
            neuron.bias = attribute_as_double(param);
        }
        else if (attribute_name == "start_delay")
        {
            neuron.start_delay = static_cast<int>(param);
        }
        quantize_parameters(neuron);
    }

    sanafe::PipelineResult update(const size_t neuron_address,
            const std::optional<double> current_in,
            const long int /*timestep*/) override
    {
        ensure_neuron(neuron_address);
        Neuron &neuron = neurons.at(neuron_address);
        sanafe::PipelineResult output{};
        if (neuron.local_steps < neuron.start_delay)
        {
            neuron.local_steps++;
            output.status = sanafe::idle;
            return output;
        }
        neuron.local_steps++;

        bool fired = false;
        if (arithmetic == "fixed")
        {
            fired = update_fixed(neuron, current_in.value_or(0.0));
        }
        else
        {
            fired = update_double(neuron, current_in.value_or(0.0));
        }
        output.status = fired ? sanafe::fired : sanafe::updated;
        return output;
    }

    void reset() override
    {
        for (Neuron &neuron : neurons)
        {
            neuron.u_real = 0.0;
            neuron.u_imag = 0.0;
            neuron.u_real_fixed = 0;
            neuron.u_imag_fixed = 0;
            neuron.spike = false;
            neuron.local_steps = 0;
        }
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const Neuron &neuron = neurons.at(neuron_address);
        return arithmetic == "fixed" ?
                state_format.dequantize(neuron.u_real_fixed) : neuron.u_real;
    }

private:
    struct Neuron
    {
        double alpha_real{0.0};
        double alpha_imag{0.0};
        double b{0.0};
        double bias{0.0};
        double u_real{0.0};
        double u_imag{0.0};
        int64_t alpha_real_fixed{0};
        int64_t alpha_imag_fixed{0};
        int64_t b_fixed{0};
        int64_t bias_fixed{0};
        int64_t u_real_fixed{0};
        int64_t u_imag_fixed{0};
        int start_delay{0};
        int local_steps{0};
        bool spike{false};
    };

    std::string arithmetic{"double"};
    FixedFormat state_format;
    FixedFormat param_format{16, 14, 1LL << 14, -(1LL << 15),
            (1LL << 15) - 1LL};
    std::vector<Neuron> neurons;

    void ensure_neuron(const size_t neuron_address)
    {
        if (neurons.size() <= neuron_address)
        {
            neurons.resize(neuron_address + 1UL);
        }
    }

    void quantize_parameters(Neuron &neuron) const
    {
        neuron.alpha_real_fixed = param_format.quantize(neuron.alpha_real);
        neuron.alpha_imag_fixed = param_format.quantize(neuron.alpha_imag);
        neuron.b_fixed = param_format.quantize(neuron.b);
        neuron.bias_fixed = param_format.quantize(neuron.bias);
    }

    bool update_double(Neuron &neuron, const double input) const
    {
        const double reset_real =
                neuron.u_real - (neuron.spike ? 0.5 : 0.0);
        const double next_real = neuron.alpha_real * reset_real -
                neuron.alpha_imag * neuron.u_imag +
                neuron.b * (input + neuron.bias);
        const double next_imag = neuron.alpha_imag * reset_real +
                neuron.alpha_real * neuron.u_imag;
        neuron.u_real = next_real;
        neuron.u_imag = next_imag;
        neuron.spike = (2.0 * next_real) > 1.0;
        return neuron.spike;
    }

    int64_t multiply_param_state(
            const int64_t parameter, const int64_t state) const
    {
        const int64_t product = parameter * state;
        return state_format.saturate(round_divide_away_from_zero(
                product, param_format.scale));
    }

    int64_t parameter_to_state(const int64_t parameter) const
    {
        const int64_t numerator = parameter * state_format.scale;
        return state_format.saturate(round_divide_away_from_zero(
                numerator, param_format.scale));
    }

    bool update_fixed(Neuron &neuron, const double input) const
    {
        const int64_t reset = state_format.saturate(
                neuron.u_real_fixed -
                (neuron.spike ? state_format.scale / 2LL : 0LL));
        const int64_t input_fixed = state_format.quantize(input);
        const int64_t bias_fixed = parameter_to_state(neuron.bias_fixed);
        const int64_t drive = state_format.saturate(
                input_fixed + bias_fixed);

        const int64_t real_a = multiply_param_state(
                neuron.alpha_real_fixed, reset);
        const int64_t real_b = multiply_param_state(
                neuron.alpha_imag_fixed, neuron.u_imag_fixed);
        const int64_t real_input =
                multiply_param_state(neuron.b_fixed, drive);
        const int64_t next_real = state_format.saturate(
                state_format.saturate(real_a - real_b) + real_input);

        const int64_t imag_a = multiply_param_state(
                neuron.alpha_imag_fixed, reset);
        const int64_t imag_b = multiply_param_state(
                neuron.alpha_real_fixed, neuron.u_imag_fixed);
        const int64_t next_imag =
                state_format.saturate(imag_a + imag_b);

        neuron.u_real_fixed = next_real;
        neuron.u_imag_fixed = next_imag;
        neuron.spike = next_real * 2LL > state_format.scale;
        return neuron.spike;
    }
};

extern "C" sanafe::PipelineUnit *create_GradedInput()
{
    return static_cast<sanafe::PipelineUnit *>(new GradedInput());
}

extern "C" sanafe::PipelineUnit *create_CSiLIFSynapse()
{
    return static_cast<sanafe::PipelineUnit *>(new CSiLIFSynapse());
}

extern "C" sanafe::PipelineUnit *create_CSiLIF()
{
    return static_cast<sanafe::PipelineUnit *>(new CSiLIF());
}
