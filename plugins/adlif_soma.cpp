// Copyright (c) 2026 - The University of Texas at Austin
// SPDX-License-Identifier: MIT
//
// Exact zero-initialized adLIF dynamics for the pinned SSM-inspired-LIF
// implementation, plus the graded SHD input path used by the C-SiLIF plugin.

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
class GradeRegistry
{
public:
    void claim(const size_t source_id, const void *owner)
    {
        const std::scoped_lock lock(mutex_);
        const auto existing = owners_.find(source_id);
        if (existing != owners_.end() && existing->second != owner)
        {
            throw std::runtime_error(
                    "GradedInput source ID belongs to another live chip");
        }
        owners_[source_id] = owner;
        grades_[source_id] = 0.0;
    }

    void release(const size_t source_id, const void *owner)
    {
        const std::scoped_lock lock(mutex_);
        const auto existing = owners_.find(source_id);
        if (existing != owners_.end() && existing->second == owner)
        {
            owners_.erase(existing);
            grades_.erase(source_id);
        }
    }

    void write(const size_t source_id, const void *owner, const double value)
    {
        const std::scoped_lock lock(mutex_);
        if (owners_.at(source_id) != owner)
        {
            throw std::runtime_error("GradedInput source ownership changed");
        }
        grades_.at(source_id) = value;
    }

    double read(const size_t source_id) const
    {
        const std::scoped_lock lock(mutex_);
        const auto value = grades_.find(source_id);
        if (value == grades_.end())
        {
            throw std::runtime_error(
                    "No explicitly mapped GradedInput for source ID");
        }
        return value->second;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<size_t, const void *> owners_;
    std::unordered_map<size_t, double> grades_;
};

// A function-local singleton avoids initialization-order dependencies. The
// ownership checks keep simultaneously live chips from cross-coupling IDs.
GradeRegistry &grade_registry()
{
    static GradeRegistry registry;
    return registry;
}

double attribute_as_double(const sanafe::ModelAttribute &param)
{
    if (std::holds_alternative<std::string>(param.value))
    {
        return std::stod(static_cast<std::string>(param));
    }
    return static_cast<double>(param);
}

int64_t round_divide_away_from_zero(
        const int64_t numerator, const int64_t denominator)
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
                    "Fixed-point widths must be in [2, 32]");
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
        configure(requested_bits, std::min(integer_bits, requested_bits - 1));
    }

    int64_t saturate(const int64_t value, uint64_t *counter = nullptr) const
    {
        if (counter != nullptr && (value < minimum || value > maximum))
        {
            ++(*counter);
        }
        return std::clamp(value, minimum, maximum);
    }

    int64_t quantize(const double value, uint64_t *counter = nullptr) const
    {
        const long double scaled = static_cast<long double>(value) * scale;
        if (scaled >= static_cast<long double>(maximum))
        {
            if (counter != nullptr && scaled > maximum)
            {
                ++(*counter);
            }
            return maximum;
        }
        if (scaled <= static_cast<long double>(minimum))
        {
            if (counter != nullptr && scaled < minimum)
            {
                ++(*counter);
            }
            return minimum;
        }
        return static_cast<int64_t>(std::llround(scaled));
    }

    int64_t convert_from(const int64_t value, const FixedFormat &source,
            uint64_t *counter = nullptr) const
    {
        const int shift = source.fractional_bits - fractional_bits;
        const int64_t converted = shift >= 0 ?
                round_divide_away_from_zero(value, 1LL << shift) :
                value * (1LL << -shift);
        return saturate(converted, counter);
    }

    int64_t multiply_from(const int64_t left, const int64_t right,
            const FixedFormat &left_format, const FixedFormat &right_format,
            uint64_t *counter = nullptr) const
    {
        const int shift = left_format.fractional_bits +
                right_format.fractional_bits - fractional_bits;
        const int64_t product = left * right;
        const int64_t converted = shift >= 0 ?
                round_divide_away_from_zero(product, 1LL << shift) :
                product * (1LL << -shift);
        return saturate(converted, counter);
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
        for (const size_t source_id : source_ids_)
        {
            if (source_id != unmapped_source)
            {
                grade_registry().release(source_id, this);
            }
        }
    }

    void set_attribute_hw(const std::string &,
            const sanafe::ModelAttribute &) override
    {
    }

    void set_attribute_neuron(const size_t neuron_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_neuron(neuron_address);
        if (attribute_name == "values")
        {
            values_.at(neuron_address) =
                    static_cast<std::vector<double>>(param);
            positions_.at(neuron_address) = 0UL;
        }
        else if (attribute_name == "source_id")
        {
            const size_t source_id =
                    static_cast<size_t>(static_cast<int>(param));
            if (source_ids_.at(neuron_address) != unmapped_source)
            {
                grade_registry().release(source_ids_.at(neuron_address), this);
            }
            source_ids_.at(neuron_address) = source_id;
            grade_registry().claim(source_id, this);
        }
    }

    sanafe::PipelineResult update(const size_t neuron_address,
            const std::optional<double> current_in, const long int) override
    {
        if (current_in.value_or(0.0) != 0.0)
        {
            throw std::runtime_error("GradedInput cannot accept current");
        }
        ensure_neuron(neuron_address);
        const size_t position = positions_.at(neuron_address)++;
        const auto &trace = values_.at(neuron_address);
        const double grade = position < trace.size() ? trace.at(position) : 0.0;
        const size_t source_id = source_ids_.at(neuron_address);
        if (source_id == unmapped_source)
        {
            throw std::runtime_error("GradedInput is missing source_id");
        }
        grade_registry().write(source_id, this, grade);

        sanafe::PipelineResult output{};
        output.status = grade != 0.0 ? sanafe::fired : sanafe::idle;
        return output;
    }

    void reset() override
    {
        std::fill(positions_.begin(), positions_.end(), 0UL);
        for (const size_t source_id : source_ids_)
        {
            if (source_id != unmapped_source)
            {
                grade_registry().write(source_id, this, 0.0);
            }
        }
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const size_t source_id = source_ids_.at(neuron_address);
        return source_id == unmapped_source ?
                0.0 : grade_registry().read(source_id);
    }

private:
    std::vector<std::vector<double>> values_;
    std::vector<size_t> positions_;
    std::vector<size_t> source_ids_;
    static constexpr size_t unmapped_source =
            std::numeric_limits<size_t>::max();

    void ensure_neuron(const size_t neuron_address)
    {
        const size_t required = neuron_address + 1UL;
        if (values_.size() < required)
        {
            values_.resize(required);
            positions_.resize(required, 0UL);
            source_ids_.resize(required, unmapped_source);
        }
    }
};

class AdLIFSynapse : public sanafe::SynapseUnit
{
public:
    AdLIFSynapse()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"w", "Stored synaptic weight."},
                {"weight", "Stored synaptic weight."},
                {"graded", "Multiply by the current graded input value."}});
    }

    void set_attribute_hw(const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        if (attribute_name == "graded")
        {
            graded_ = static_cast<bool>(param);
        }
    }

    void set_attribute_edge(const size_t synapse_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_synapse(synapse_address);
        if (attribute_name == "w" || attribute_name == "weight")
        {
            weights_.at(synapse_address) = attribute_as_double(param);
        }
    }

    void track_connection(const size_t synapse_address,
            const size_t src_neuron_id, const size_t) override
    {
        ensure_synapse(synapse_address);
        source_ids_.at(synapse_address) = src_neuron_id;
    }

    sanafe::PipelineResult update(const size_t synapse_address,
            const bool read, const long int) override
    {
        sanafe::PipelineResult output{};
        if (!read)
        {
            output.current = 0.0;
            return output;
        }
        ensure_synapse(synapse_address);
        const double grade = graded_ ?
                grade_registry().read(source_ids_.at(synapse_address)) : 1.0;
        output.current = weights_.at(synapse_address) * grade;
        return output;
    }

    void reset() override {}

private:
    bool graded_{false};
    std::vector<double> weights_;
    std::vector<size_t> source_ids_;

    void ensure_synapse(const size_t synapse_address)
    {
        const size_t required = synapse_address + 1UL;
        if (weights_.size() < required)
        {
            weights_.resize(required, 0.0);
            source_ids_.resize(required, 0UL);
        }
    }
};

class AdLIF : public sanafe::SomaUnit
{
public:
    AdLIF()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"alpha", "Clamped membrane decay."},
                {"beta", "Clamped adaptation decay."},
                {"a", "Membrane-to-adaptation coupling."},
                {"b", "Spike-to-adaptation gain."},
                {"bias", "BatchNorm-folded additive input bias."},
                {"start_delay", "Steps before the first model step."},
                {"arithmetic", "Arithmetic mode: double or fixed."},
                {"state_bits", "Signed fixed-point state width."},
                {"param_bits", "Signed fixed-point parameter width."},
                {"state_int_bits", "State magnitude bits."},
                {"drive_int_bits", "Summed-input/drive magnitude bits."},
                {"decay_int_bits", "Alpha/beta magnitude bits."},
                {"coupling_int_bits", "Coupling-a magnitude bits."},
                {"gain_int_bits", "Gain-b magnitude bits."},
                {"bias_int_bits", "Bias magnitude bits."},
                {"u_bits", "Membrane-state width override."},
                {"w_bits", "Adaptation-state width override."},
                {"alpha_bits", "Membrane-decay width override."},
                {"beta_bits", "Adaptation-decay width override."},
                {"a_bits", "Coupling-a width override."},
                {"b_bits", "Gain-b width override."},
                {"bias_bits", "Folded-bias width override."},
                {"mutation_drop_reset", "Test-only reset-term mutation."},
        });
    }

    void set_attribute_hw(const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        if (attribute_name == "arithmetic")
        {
            arithmetic_ = static_cast<std::string>(param);
            if (arithmetic_ != "double" && arithmetic_ != "fixed")
            {
                throw std::invalid_argument(
                        "AdLIF arithmetic must be 'double' or 'fixed'");
            }
        }
        else if (attribute_name == "state_bits")
        {
            const int bits = static_cast<int>(param);
            if (!u_bits_overridden_) u_format_.configure_width(bits);
            if (!w_bits_overridden_) w_format_.configure_width(bits);
            drive_format_.configure_width(bits);
        }
        else if (attribute_name == "param_bits")
        {
            const int bits = static_cast<int>(param);
            if (!alpha_bits_overridden_) alpha_format_.configure_width(bits);
            if (!beta_bits_overridden_) beta_format_.configure_width(bits);
            if (!a_bits_overridden_) coupling_format_.configure_width(bits);
            if (!b_bits_overridden_) gain_format_.configure_width(bits);
            if (!bias_bits_overridden_) bias_format_.configure_width(bits);
        }
        else if (attribute_name == "state_int_bits")
        {
            u_format_.configure(u_format_.bits, static_cast<int>(param));
            w_format_.configure(w_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "drive_int_bits")
        {
            drive_format_.configure(
                    drive_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "decay_int_bits")
        {
            alpha_format_.configure(
                    alpha_format_.bits, static_cast<int>(param));
            beta_format_.configure(
                    beta_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "coupling_int_bits")
        {
            coupling_format_.configure(
                    coupling_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "gain_int_bits")
        {
            gain_format_.configure(gain_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "bias_int_bits")
        {
            bias_format_.configure(bias_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "u_bits")
        {
            u_format_.configure_width(static_cast<int>(param));
            u_bits_overridden_ = true;
        }
        else if (attribute_name == "w_bits")
        {
            w_format_.configure_width(static_cast<int>(param));
            w_bits_overridden_ = true;
        }
        else if (attribute_name == "alpha_bits")
        {
            alpha_format_.configure_width(static_cast<int>(param));
            alpha_bits_overridden_ = true;
        }
        else if (attribute_name == "beta_bits")
        {
            beta_format_.configure_width(static_cast<int>(param));
            beta_bits_overridden_ = true;
        }
        else if (attribute_name == "a_bits")
        {
            coupling_format_.configure_width(static_cast<int>(param));
            a_bits_overridden_ = true;
        }
        else if (attribute_name == "b_bits")
        {
            gain_format_.configure_width(static_cast<int>(param));
            b_bits_overridden_ = true;
        }
        else if (attribute_name == "bias_bits")
        {
            bias_format_.configure_width(static_cast<int>(param));
            bias_bits_overridden_ = true;
        }
        else if (attribute_name == "mutation_drop_reset")
        {
            mutation_drop_reset_ = static_cast<bool>(param);
        }
        requantize_all_parameters();
    }

    void set_attribute_neuron(const size_t neuron_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_neuron(neuron_address);
        Neuron &neuron = neurons_.at(neuron_address);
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
            const std::optional<double> current_in, const long int) override
    {
        ensure_neuron(neuron_address);
        Neuron &neuron = neurons_.at(neuron_address);
        sanafe::PipelineResult output{};
        if (neuron.local_steps < neuron.start_delay)
        {
            ++neuron.local_steps;
            output.status = sanafe::idle;
            return output;
        }
        ++neuron.local_steps;
        const double input = current_in.value_or(0.0);
        const bool fired = arithmetic_ == "fixed" ?
                update_fixed(neuron, input) : update_double(neuron, input);
        output.status = fired ? sanafe::fired : sanafe::updated;
        return output;
    }

    void reset() override
    {
        for (Neuron &neuron : neurons_)
        {
            neuron.u = 0.0;
            neuron.w = 0.0;
            neuron.u_fixed = 0;
            neuron.w_fixed = 0;
            neuron.spike = false;
            neuron.local_steps = 0;
            neuron.saturation_count = 0;
        }
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const Neuron &neuron = neurons_.at(neuron_address);
        return arithmetic_ == "fixed" ?
                u_format_.dequantize(neuron.u_fixed) : neuron.u;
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
        uint64_t saturation_count{0};
    };

    std::string arithmetic_{"double"};
    FixedFormat u_format_{32, 8, 23, 1LL << 23,
            -(1LL << 31), (1LL << 31) - 1LL};
    FixedFormat w_format_{32, 8, 23, 1LL << 23,
            -(1LL << 31), (1LL << 31) - 1LL};
    FixedFormat drive_format_{32, 8, 23, 1LL << 23,
            -(1LL << 31), (1LL << 31) - 1LL};
    FixedFormat alpha_format_{24, 0, 23, 1LL << 23,
            -(1LL << 23), (1LL << 23) - 1LL};
    FixedFormat beta_format_{24, 0, 23, 1LL << 23,
            -(1LL << 23), (1LL << 23) - 1LL};
    FixedFormat coupling_format_{24, 1, 22, 1LL << 22,
            -(1LL << 23), (1LL << 23) - 1LL};
    FixedFormat gain_format_{24, 1, 22, 1LL << 22,
            -(1LL << 23), (1LL << 23) - 1LL};
    FixedFormat bias_format_{24, 4, 19, 1LL << 19,
            -(1LL << 23), (1LL << 23) - 1LL};
    std::vector<Neuron> neurons_;
    bool mutation_drop_reset_{false};
    bool u_bits_overridden_{false};
    bool w_bits_overridden_{false};
    bool alpha_bits_overridden_{false};
    bool beta_bits_overridden_{false};
    bool a_bits_overridden_{false};
    bool b_bits_overridden_{false};
    bool bias_bits_overridden_{false};

    void ensure_neuron(const size_t neuron_address)
    {
        if (neurons_.size() <= neuron_address)
        {
            neurons_.resize(neuron_address + 1UL);
        }
    }

    void requantize_all_parameters()
    {
        for (Neuron &neuron : neurons_)
        {
            quantize_parameters(neuron);
        }
    }

    void quantize_parameters(Neuron &neuron)
    {
        neuron.alpha_fixed = alpha_format_.quantize(
                neuron.alpha, &neuron.saturation_count);
        neuron.beta_fixed = beta_format_.quantize(
                neuron.beta, &neuron.saturation_count);
        neuron.a_fixed = coupling_format_.quantize(
                neuron.a, &neuron.saturation_count);
        neuron.b_fixed = gain_format_.quantize(
                neuron.b, &neuron.saturation_count);
        neuron.bias_fixed = bias_format_.quantize(
                neuron.bias, &neuron.saturation_count);
    }

    bool update_double(Neuron &neuron, const double input) const
    {
        const double reset = mutation_drop_reset_ ? 0.0 :
                (neuron.spike ? 1.0 : 0.0);
        const double next_w = neuron.beta * neuron.w + neuron.a * neuron.u +
                neuron.b * reset;
        const double next_u = neuron.alpha * (neuron.u - reset) +
                (1.0 - neuron.alpha) * (input + neuron.bias - next_w);
        neuron.w = next_w;
        neuron.u = next_u;
        neuron.spike = next_u > 1.0;
        return neuron.spike;
    }

    bool update_fixed(Neuron &neuron, const double input) const
    {
        uint64_t &counter = neuron.saturation_count;
        const int64_t reset = mutation_drop_reset_ || !neuron.spike ?
                0LL : u_format_.scale;
        const int64_t input_fixed =
                drive_format_.quantize(input, &counter);
        const int64_t bias_drive = drive_format_.convert_from(
                neuron.bias_fixed, bias_format_, &counter);
        const int64_t drive = drive_format_.saturate(
                input_fixed + bias_drive, &counter);
        const int64_t drive_u = u_format_.convert_from(
                drive, drive_format_, &counter);

        const int64_t w_beta = w_format_.multiply_from(neuron.beta_fixed,
                neuron.w_fixed, beta_format_, w_format_, &counter);
        const int64_t w_a = w_format_.multiply_from(neuron.a_fixed,
                neuron.u_fixed, coupling_format_, u_format_, &counter);
        const int64_t w_b = w_format_.multiply_from(neuron.b_fixed,
                reset, gain_format_, u_format_, &counter);
        const int64_t next_w = w_format_.saturate(
                w_format_.saturate(w_beta + w_a, &counter) + w_b,
                &counter);

        const int64_t u_reset = u_format_.saturate(
                neuron.u_fixed - reset, &counter);
        const int64_t w_u = u_format_.convert_from(
                next_w, w_format_, &counter);
        const int64_t drive_minus_w = u_format_.saturate(
                drive_u - w_u, &counter);
        const int64_t u_decay = u_format_.multiply_from(neuron.alpha_fixed,
                u_reset, alpha_format_, u_format_, &counter);
        const int64_t one_minus_alpha =
                alpha_format_.scale - neuron.alpha_fixed;
        const int64_t u_drive = u_format_.multiply_from(one_minus_alpha,
                drive_minus_w, alpha_format_, u_format_, &counter);
        const int64_t next_u = u_format_.saturate(
                u_decay + u_drive, &counter);

        neuron.w_fixed = next_w;
        neuron.u_fixed = next_u;
        neuron.spike = next_u > u_format_.scale;
        return neuron.spike;
    }
};

extern "C" sanafe::PipelineUnit *create_GradedInput()
{
    return static_cast<sanafe::PipelineUnit *>(new GradedInput());
}

extern "C" sanafe::PipelineUnit *create_AdLIFSynapse()
{
    return static_cast<sanafe::PipelineUnit *>(new AdLIFSynapse());
}

extern "C" sanafe::PipelineUnit *create_AdLIF()
{
    return static_cast<sanafe::PipelineUnit *>(new AdLIF());
}
