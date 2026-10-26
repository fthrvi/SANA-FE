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
#include <mutex>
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
// A graded event carries only a Boolean firing indication through SANA-FE, so
// the companion input and synapse units exchange its magnitude here.  Keys are
// explicit global neuron IDs supplied by the exporter; they are not inferred
// from unit-local addresses.  Ownership checks reject two live chips using the
// same IDs, while the mutex makes a single chip safe with worker threads.
class GradeRegistry
{
public:
    void claim(const size_t source_id, const void *owner)
    {
        const std::scoped_lock lock(mutex);
        const auto existing = owners.find(source_id);
        if (existing != owners.end() && existing->second != owner)
        {
            throw std::runtime_error(
                    "GradedInput source ID is already owned by another live chip");
        }
        owners[source_id] = owner;
        grades[source_id] = 0.0;
    }

    void release(const size_t source_id, const void *owner)
    {
        const std::scoped_lock lock(mutex);
        const auto existing = owners.find(source_id);
        if (existing != owners.end() && existing->second == owner)
        {
            owners.erase(existing);
            grades.erase(source_id);
        }
    }

    void write(const size_t source_id, const void *owner, const double value)
    {
        const std::scoped_lock lock(mutex);
        if (owners.at(source_id) != owner)
        {
            throw std::runtime_error("GradedInput source ownership changed");
        }
        grades.at(source_id) = value;
    }

    double read(const size_t source_id) const
    {
        const std::scoped_lock lock(mutex);
        const auto value = grades.find(source_id);
        if (value == grades.end())
        {
            throw std::runtime_error(
                    "No explicitly mapped GradedInput for synapse source ID");
        }
        return value->second;
    }

private:
    mutable std::mutex mutex;
    std::unordered_map<size_t, const void *> owners;
    std::unordered_map<size_t, double> grades;
};

GradeRegistry grade_registry;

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
    int integer_bits{8}; // magnitude bits; sign is separate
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
        // Architecture attributes are stored in an unordered map, so width
        // may arrive before or after the matching integer-bit attribute.
        configure(requested_bits,
                std::min(integer_bits, requested_bits - 1));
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
        register_attributes(std::unordered_map<std::string, std::string>{
                {"values", "Per-timestep graded values; zero means no event."},
                {"source_id", "Explicit global source-neuron ID."}});
    }

    ~GradedInput() override
    {
        for (const auto source_id : source_ids)
        {
            if (source_id != unmapped_source)
            {
                grade_registry.release(source_id, this);
            }
        }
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
        else if (attribute_name == "source_id")
        {
            const size_t source_id = static_cast<size_t>(static_cast<int>(param));
            if (source_ids.at(neuron_address) != unmapped_source)
            {
                grade_registry.release(source_ids.at(neuron_address), this);
            }
            source_ids.at(neuron_address) = source_id;
            grade_registry.claim(source_id, this);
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
        const size_t source_id = source_ids.at(neuron_address);
        if (source_id == unmapped_source)
        {
            throw std::runtime_error("GradedInput is missing explicit source_id");
        }
        grade_registry.write(source_id, this, grade);

        sanafe::PipelineResult output{};
        output.status = grade != 0.0 ? sanafe::fired : sanafe::idle;
        return output;
    }

    void reset() override
    {
        std::fill(positions.begin(), positions.end(), 0UL);
        for (const auto source_id : source_ids)
        {
            if (source_id != unmapped_source)
            {
                grade_registry.write(source_id, this, 0.0);
            }
        }
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const size_t source_id = source_ids.at(neuron_address);
        return source_id == unmapped_source ? 0.0 : grade_registry.read(source_id);
    }

private:
    std::vector<std::vector<double>> values;
    std::vector<size_t> positions;
    std::vector<size_t> source_ids;
    static constexpr size_t unmapped_source =
            std::numeric_limits<size_t>::max();

    void ensure_neuron(const size_t neuron_address)
    {
        const size_t required = neuron_address + 1UL;
        if (values.size() < required)
        {
            values.resize(required);
            positions.resize(required, 0UL);
            source_ids.resize(required, unmapped_source);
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
            grade = grade_registry.read(source);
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
                {"state_int_bits", "State magnitude bits (sign excluded)."},
                {"alpha_int_bits", "Alpha magnitude bits (sign excluded)."},
                {"gain_int_bits", "Gain magnitude bits (sign excluded)."},
                {"bias_int_bits", "Bias magnitude bits (sign excluded)."},
                {"u_real_bits", "Real-state width override."},
                {"u_imag_bits", "Imaginary-state width override."},
                {"alpha_real_bits", "Real-decay width override."},
                {"alpha_imag_bits", "Imaginary-decay width override."},
                {"b_bits", "Input-gain width override."},
                {"bias_bits", "Folded-bias width override."},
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
            if (!real_bits_overridden_)
                real_state_format.configure_width(static_cast<int>(param));
            if (!imag_bits_overridden_)
                imag_state_format.configure_width(static_cast<int>(param));
        }
        else if (attribute_name == "param_bits")
        {
            const int bits = static_cast<int>(param);
            if (!alpha_real_bits_overridden_)
                alpha_real_format.configure_width(bits);
            if (!alpha_imag_bits_overridden_)
                alpha_imag_format.configure_width(bits);
            if (!gain_bits_overridden_) gain_format.configure_width(bits);
            if (!bias_bits_overridden_) bias_format.configure_width(bits);
        }
        else if (attribute_name == "state_int_bits")
        {
            real_state_format.configure(
                    real_state_format.bits, static_cast<int>(param));
            imag_state_format.configure(
                    imag_state_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "alpha_int_bits")
        {
            alpha_real_format.configure(
                    alpha_real_format.bits, static_cast<int>(param));
            alpha_imag_format.configure(
                    alpha_imag_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "gain_int_bits")
        {
            gain_format.configure(gain_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "bias_int_bits")
        {
            bias_format.configure(bias_format.bits, static_cast<int>(param));
        }
        else if (attribute_name == "u_real_bits")
        {
            real_state_format.configure_width(static_cast<int>(param));
            real_bits_overridden_ = true;
        }
        else if (attribute_name == "u_imag_bits")
        {
            imag_state_format.configure_width(static_cast<int>(param));
            imag_bits_overridden_ = true;
        }
        else if (attribute_name == "alpha_real_bits")
        {
            alpha_real_format.configure_width(static_cast<int>(param));
            alpha_real_bits_overridden_ = true;
        }
        else if (attribute_name == "alpha_imag_bits")
        {
            alpha_imag_format.configure_width(static_cast<int>(param));
            alpha_imag_bits_overridden_ = true;
        }
        else if (attribute_name == "b_bits")
        {
            gain_format.configure_width(static_cast<int>(param));
            gain_bits_overridden_ = true;
        }
        else if (attribute_name == "bias_bits")
        {
            bias_format.configure_width(static_cast<int>(param));
            bias_bits_overridden_ = true;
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
                real_state_format.dequantize(neuron.u_real_fixed) : neuron.u_real;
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
    FixedFormat real_state_format;
    FixedFormat imag_state_format;
    FixedFormat alpha_real_format{16, 0, 15, 1LL << 15, -(1LL << 15),
            (1LL << 15) - 1LL};
    FixedFormat alpha_imag_format{16, 0, 15, 1LL << 15, -(1LL << 15),
            (1LL << 15) - 1LL};
    FixedFormat gain_format{16, 1, 14, 1LL << 14, -(1LL << 15),
            (1LL << 15) - 1LL};
    FixedFormat bias_format{16, 2, 13, 1LL << 13, -(1LL << 15),
            (1LL << 15) - 1LL};
    std::vector<Neuron> neurons;
    bool real_bits_overridden_{false};
    bool imag_bits_overridden_{false};
    bool alpha_real_bits_overridden_{false};
    bool alpha_imag_bits_overridden_{false};
    bool gain_bits_overridden_{false};
    bool bias_bits_overridden_{false};

    void ensure_neuron(const size_t neuron_address)
    {
        if (neurons.size() <= neuron_address)
        {
            neurons.resize(neuron_address + 1UL);
        }
    }

    void quantize_parameters(Neuron &neuron) const
    {
        neuron.alpha_real_fixed = alpha_real_format.quantize(neuron.alpha_real);
        neuron.alpha_imag_fixed = alpha_imag_format.quantize(neuron.alpha_imag);
        neuron.b_fixed = gain_format.quantize(neuron.b);
        neuron.bias_fixed = bias_format.quantize(neuron.bias);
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

    int64_t multiply_formats(const int64_t parameter,
            const int64_t state, const FixedFormat &parameter_format,
            const FixedFormat &state_format,
            const FixedFormat &target_format) const
    {
        const int64_t product = parameter * state;
        const int shift = parameter_format.fractional_bits +
                state_format.fractional_bits - target_format.fractional_bits;
        const int64_t converted = shift >= 0 ?
                round_divide_away_from_zero(product, 1LL << shift) :
                product * (1LL << -shift);
        return target_format.saturate(converted);
    }

    int64_t convert_format(const int64_t value, const FixedFormat &source,
            const FixedFormat &target) const
    {
        const int shift = source.fractional_bits - target.fractional_bits;
        const int64_t converted = shift >= 0 ?
                round_divide_away_from_zero(value, 1LL << shift) :
                value * (1LL << -shift);
        return target.saturate(converted);
    }

    bool update_fixed(Neuron &neuron, const double input) const
    {
        const int64_t reset = real_state_format.saturate(
                neuron.u_real_fixed -
                (neuron.spike ? real_state_format.scale / 2LL : 0LL));
        const int64_t input_fixed = real_state_format.quantize(input);
        const int64_t bias_fixed =
                convert_format(neuron.bias_fixed, bias_format, real_state_format);
        const int64_t drive = real_state_format.saturate(
                input_fixed + bias_fixed);

        const int64_t real_a = multiply_formats(neuron.alpha_real_fixed, reset,
                alpha_real_format, real_state_format, real_state_format);
        const int64_t real_b = multiply_formats(neuron.alpha_imag_fixed,
                neuron.u_imag_fixed, alpha_imag_format, imag_state_format,
                real_state_format);
        const int64_t real_input =
                multiply_formats(neuron.b_fixed, drive, gain_format,
                        real_state_format, real_state_format);
        const int64_t next_real = real_state_format.saturate(
                real_state_format.saturate(real_a - real_b) + real_input);

        const int64_t imag_a = multiply_formats(neuron.alpha_imag_fixed,
                reset, alpha_imag_format, real_state_format,
                imag_state_format);
        const int64_t imag_b = multiply_formats(neuron.alpha_real_fixed,
                neuron.u_imag_fixed, alpha_real_format, imag_state_format,
                imag_state_format);
        const int64_t next_imag =
                imag_state_format.saturate(imag_a + imag_b);

        neuron.u_real_fixed = next_real;
        neuron.u_imag_fixed = next_imag;
        neuron.spike = next_real * 2LL > real_state_format.scale;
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
