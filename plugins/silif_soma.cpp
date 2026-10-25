// Copyright (c) 2026 - The University of Texas at Austin
// SPDX-License-Identifier: MIT
//
// Exact zero-initialized SiLIF soma for the pinned snns.py SiLIFLayer.

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    int integer_bits{8};
    int fractional_bits{15};
    int64_t scale{1LL << 15};
    int64_t minimum{-(1LL << 23)};
    int64_t maximum{(1LL << 23) - 1LL};

    void configure(const int requested_bits, const int requested_integer_bits)
    {
        if (requested_bits < 2 || requested_bits > 32)
        {
            throw std::invalid_argument(
                    "Fixed-point widths must be in the range [2, 32]");
        }
        if (requested_integer_bits < 0 ||
                requested_integer_bits >= requested_bits)
        {
            throw std::invalid_argument(
                    "Fixed-point magnitude bits must be in [0, width - 1]");
        }
        bits = requested_bits;
        integer_bits = requested_integer_bits;
        fractional_bits = bits - 1 - integer_bits;
        scale = 1LL << fractional_bits;
        minimum = -(1LL << (bits - 1));
        maximum = (1LL << (bits - 1)) - 1LL;
    }

    void configure_width(const int requested_bits)
    {
        configure(requested_bits,
                std::min(integer_bits, requested_bits - 1));
    }

    int64_t saturate(const int64_t value) const
    {
        return std::clamp(value, minimum, maximum);
    }

    int64_t convert_from(
            const int64_t value, const FixedFormat &source) const
    {
        const int fractional_shift =
                source.fractional_bits - fractional_bits;
        if (fractional_shift >= 0)
        {
            return saturate(round_divide_away_from_zero(
                    value, 1LL << fractional_shift));
        }
        const int64_t multiplier = 1LL << (-fractional_shift);
        if (value > maximum / multiplier)
        {
            return maximum;
        }
        if (value < minimum / multiplier)
        {
            return minimum;
        }
        return saturate(value * multiplier);
    }

    int64_t multiply_from(const int64_t left, const int64_t right,
            const FixedFormat &left_format,
            const FixedFormat &right_format) const
    {
        const int source_fractional_bits = left_format.fractional_bits +
                right_format.fractional_bits;
        const int fractional_shift = source_fractional_bits - fractional_bits;
        // Each operand is at most signed 32-bit, so the product fits int64_t.
        const int64_t product = left * right;
        if (fractional_shift >= 0)
        {
            return saturate(round_divide_away_from_zero(
                    product, 1LL << fractional_shift));
        }
        const int64_t multiplier = 1LL << (-fractional_shift);
        if (product > maximum / multiplier)
        {
            return maximum;
        }
        if (product < minimum / multiplier)
        {
            return minimum;
        }
        return saturate(product * multiplier);
    }

    int64_t quantize(const double value) const
    {
        const long double scaled = static_cast<long double>(value) * scale;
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

class SiLIF : public sanafe::SomaUnit
{
public:
    SiLIF()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"alpha", "Derived membrane decay."},
                {"beta", "Derived adaptation decay."},
                {"a", "Clamped membrane-to-adaptation coupling."},
                {"b", "Clamped spike-to-adaptation coupling."},
                {"bias", "BatchNorm-folded additive input bias."},
                {"start_delay", "Simulator steps before the first model step."},
                {"arithmetic", "Arithmetic mode: double or fixed."},
                {"state_bits", "Signed fixed-point state width."},
                {"param_bits", "Signed fixed-point parameter width."},
                {"state_int_bits", "State magnitude bits (sign excluded)."},
                {"decay_int_bits", "Decay magnitude bits (sign excluded)."},
                {"a_int_bits", "a magnitude bits (sign excluded)."},
                {"b_int_bits", "b magnitude bits (sign excluded)."},
                {"bias_int_bits", "Bias magnitude bits (sign excluded)."},
                {"drive_int_bits", "Input/drive magnitude bits (sign excluded)."},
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
                        "SiLIF arithmetic must be 'double' or 'fixed'");
            }
        }
        else if (attribute_name == "state_bits")
        {
            const int bits = static_cast<int>(param);
            state_format.configure_width(bits);
            drive_format.configure_width(bits);
        }
        else if (attribute_name == "param_bits")
        {
            const int bits = static_cast<int>(param);
            decay_format.configure_width(bits);
            a_format.configure_width(bits);
            b_format.configure_width(bits);
            bias_format.configure_width(bits);
        }
        else if (attribute_name == "state_int_bits")
        {
            state_format.configure(state_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "decay_int_bits")
        {
            decay_format.configure(decay_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "a_int_bits")
        {
            a_format.configure(a_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "b_int_bits")
        {
            b_format.configure(b_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "bias_int_bits")
        {
            bias_format.configure(bias_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "drive_int_bits")
        {
            drive_format.configure(drive_format.bits, static_cast<int>(param));
        }
    }

    void set_attribute_neuron(const size_t neuron_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_neuron(neuron_address);
        Neuron &neuron = neurons.at(neuron_address);
        if (attribute_name == "alpha")
        {
            neuron.alpha = attribute_as_double(param);
        }
        else if (attribute_name == "beta")
        {
            neuron.beta = attribute_as_double(param);
        }
        else if (attribute_name == "a")
        {
            neuron.a = attribute_as_double(param);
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

        const bool fired = arithmetic == "fixed" ?
                update_fixed(neuron, current_in.value_or(0.0)) :
                update_double(neuron, current_in.value_or(0.0));
        output.status = fired ? sanafe::fired : sanafe::updated;
        return output;
    }

    void reset() override
    {
        for (Neuron &neuron : neurons)
        {
            neuron.u = 0.0;
            neuron.w = 0.0;
            neuron.u_fixed = 0;
            neuron.w_fixed = 0;
            neuron.spike = false;
            neuron.local_steps = 0;
        }
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const Neuron &neuron = neurons.at(neuron_address);
        return arithmetic == "fixed" ?
                state_format.dequantize(neuron.u_fixed) : neuron.u;
    }

private:
    struct Neuron
    {
        double alpha{0.0};
        double beta{0.0};
        double a{0.0};
        double b{0.0};
        double bias{0.0};
        double u{0.0};
        double w{0.0};
        int64_t alpha_fixed{0};
        int64_t beta_fixed{0};
        int64_t a_fixed{0};
        int64_t b_fixed{0};
        int64_t bias_fixed{0};
        int64_t u_fixed{0};
        int64_t w_fixed{0};
        int start_delay{0};
        int local_steps{0};
        bool spike{false};
    };

    std::string arithmetic{"double"};
    FixedFormat state_format{32, 8, 23, 1LL << 23, -(1LL << 31),
            (1LL << 31) - 1LL};
    FixedFormat decay_format{24, 0, 23, 1LL << 23, -(1LL << 23),
            (1LL << 23) - 1LL};
    FixedFormat a_format{24, 0, 23, 1LL << 23, -(1LL << 23),
            (1LL << 23) - 1LL};
    FixedFormat b_format{24, 1, 22, 1LL << 22, -(1LL << 23),
            (1LL << 23) - 1LL};
    FixedFormat bias_format{24, 4, 19, 1LL << 19, -(1LL << 23),
            (1LL << 23) - 1LL};
    FixedFormat drive_format{32, 8, 23, 1LL << 23, -(1LL << 31),
            (1LL << 31) - 1LL};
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
        neuron.alpha_fixed = decay_format.quantize(neuron.alpha);
        neuron.beta_fixed = decay_format.quantize(neuron.beta);
        neuron.a_fixed = a_format.quantize(neuron.a);
        neuron.b_fixed = b_format.quantize(neuron.b);
        neuron.bias_fixed = bias_format.quantize(neuron.bias);
    }

    bool update_double(Neuron &neuron, const double input) const
    {
        const double next_w = neuron.beta * neuron.w + neuron.a * neuron.u +
                neuron.b * (neuron.spike ? 1.0 : 0.0);
        const double next_u = neuron.alpha *
                        (neuron.u - (neuron.spike ? 1.0 : 0.0)) +
                (1.0 - neuron.alpha) * (input + neuron.bias - next_w);
        neuron.w = next_w;
        neuron.u = next_u;
        neuron.spike = next_u > 1.0;
        return neuron.spike;
    }

    int64_t multiply_param_state(const int64_t parameter,
            const int64_t state, const FixedFormat &format) const
    {
        return state_format.saturate(round_divide_away_from_zero(
                parameter * state, format.scale));
    }

    int64_t parameter_to_state(
            const int64_t parameter, const FixedFormat &format) const
    {
        return state_format.saturate(round_divide_away_from_zero(
                parameter * state_format.scale, format.scale));
    }

    bool update_fixed(Neuron &neuron, const double input) const
    {
        const int64_t w_beta = multiply_param_state(
                neuron.beta_fixed, neuron.w_fixed, decay_format);
        const int64_t w_a = multiply_param_state(
                neuron.a_fixed, neuron.u_fixed, a_format);
        const int64_t w_spike = neuron.spike ?
                parameter_to_state(neuron.b_fixed, b_format) : 0LL;
        const int64_t next_w = state_format.saturate(
                state_format.saturate(w_beta + w_a) + w_spike);

        const int64_t reset = state_format.saturate(
                neuron.u_fixed -
                (neuron.spike ? state_format.scale : 0LL));
        const int64_t u_alpha = multiply_param_state(
                neuron.alpha_fixed, reset, decay_format);
        const int64_t input_fixed = drive_format.quantize(input);
        const int64_t bias_fixed =
                drive_format.convert_from(neuron.bias_fixed, bias_format);
        const int64_t w_drive =
                drive_format.convert_from(next_w, state_format);
        const int64_t drive = drive_format.saturate(
                drive_format.saturate(input_fixed + bias_fixed) - w_drive);
        const int64_t one_minus_alpha =
                decay_format.scale - neuron.alpha_fixed;
        const int64_t u_drive = state_format.multiply_from(one_minus_alpha,
                drive, decay_format, drive_format);
        const int64_t next_u = state_format.saturate(u_alpha + u_drive);

        neuron.w_fixed = next_w;
        neuron.u_fixed = next_u;
        neuron.spike = next_u > state_format.scale;
        return neuron.spike;
    }
};

extern "C" sanafe::PipelineUnit *create_SiLIF()
{
    return static_cast<sanafe::PipelineUnit *>(new SiLIF());
}
