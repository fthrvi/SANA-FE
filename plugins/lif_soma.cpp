// Copyright (c) 2026 - The University of Texas at Austin
// SPDX-License-Identifier: MIT
//
// LIF soma and graded SHD input path for the pinned SSM-inspired-LIF model.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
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
                    "LIF graded source ID belongs to another live chip");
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
            throw std::runtime_error("LIF graded source ownership changed");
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
                    "No explicitly mapped LIF graded source ID");
        }
        return value->second;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<size_t, const void *> owners_;
    std::unordered_map<size_t, double> grades_;
};

// The registry is the one intentional process-wide object: separate input and
// synapse units need a synchronized exchange because the simulator event is
// Boolean. All neuron state and counters remain instance-owned.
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
                    "LIF fixed widths must be in [2, 32]");
        }
        if (requested_integer_bits < 0 ||
                requested_integer_bits >= requested_bits)
        {
            throw std::invalid_argument(
                    "LIF integer magnitude bits must be in [0, width - 1]");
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

    int64_t saturate(const int64_t value, uint64_t &counter) const
    {
        if (value < minimum || value > maximum)
        {
            counter++;
        }
        return std::clamp(value, minimum, maximum);
    }

    int64_t quantize(const double value, uint64_t &counter) const
    {
        const long double scaled = static_cast<long double>(value) * scale;
        if (scaled > static_cast<long double>(maximum) + 0.5L)
        {
            counter++;
            return maximum;
        }
        if (scaled < static_cast<long double>(minimum) - 0.5L)
        {
            counter++;
            return minimum;
        }
        const int64_t rounded = static_cast<int64_t>(std::llround(scaled));
        return saturate(rounded, counter);
    }

    double dequantize(const int64_t value) const
    {
        return static_cast<double>(value) / static_cast<double>(scale);
    }
};
} // namespace

class LIFGradedInput : public sanafe::SomaUnit
{
public:
    LIFGradedInput()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"values", "Per-timestep graded input values."},
                {"source_id", "Explicit global source-neuron ID."}});
    }

    ~LIFGradedInput() override
    {
        for (const size_t source_id : source_ids_)
        {
            if (source_id != unmapped_source)
            {
                grade_registry().release(source_id, this);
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
            values_.at(neuron_address) =
                    static_cast<std::vector<double>>(param);
            positions_.at(neuron_address) = 0UL;
        }
        else if (attribute_name == "source_id")
        {
            const size_t source_id =
                    static_cast<size_t>(static_cast<int>(param));
            const size_t old_source = source_ids_.at(neuron_address);
            if (old_source != unmapped_source)
            {
                grade_registry().release(old_source, this);
            }
            source_ids_.at(neuron_address) = source_id;
            grade_registry().claim(source_id, this);
        }
    }

    sanafe::PipelineResult update(const size_t neuron_address,
            const std::optional<double> current_in,
            const long int /*timestep*/) override
    {
        if (current_in.value_or(0.0) != 0.0)
        {
            throw std::runtime_error(
                    "LIFGradedInput cannot accept incoming current");
        }
        ensure_neuron(neuron_address);
        const size_t position = positions_.at(neuron_address)++;
        const auto &trace = values_.at(neuron_address);
        const double grade = position < trace.size() ? trace.at(position) : 0.0;
        const size_t source_id = source_ids_.at(neuron_address);
        if (source_id == unmapped_source)
        {
            throw std::runtime_error("LIFGradedInput has no source_id");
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
    static constexpr size_t unmapped_source =
            std::numeric_limits<size_t>::max();
    std::vector<std::vector<double>> values_;
    std::vector<size_t> positions_;
    std::vector<size_t> source_ids_;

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

class LIFSynapse : public sanafe::SynapseUnit
{
public:
    LIFSynapse()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"w", "Stored synaptic weight."},
                {"weight", "Stored synaptic weight."},
                {"graded", "Multiply by the current graded input."}});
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
            const size_t src_neuron_id,
            const size_t /*dest_neuron_id*/) override
    {
        ensure_synapse(synapse_address);
        source_ids_.at(synapse_address) = src_neuron_id;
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

class LIFSoma : public sanafe::SomaUnit
{
public:
    LIFSoma()
    {
        register_attributes(std::unordered_map<std::string, std::string>{
                {"alpha", "Clamped LIF decay."},
                {"bias", "BatchNorm-folded additive input bias."},
                {"start_delay", "Simulator steps before the first model step."},
                {"arithmetic", "Arithmetic mode: double or fixed."},
                {"state_bits", "Signed fixed-point state width."},
                {"param_bits", "Signed fixed-point parameter width."},
                {"state_int_bits", "State magnitude bits, excluding sign."},
                {"alpha_int_bits", "Alpha magnitude bits, excluding sign."},
                {"bias_int_bits", "Bias magnitude bits, excluding sign."},
                {"u_bits", "Per-neuron membrane-state width override."},
                {"alpha_bits", "Per-neuron decay-parameter width override."},
                {"bias_bits", "Per-neuron folded-bias width override."},
                {"drop_reset", "Test-only equation mutation."},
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
                        "LIFSoma arithmetic must be double or fixed");
            }
        }
        else if (attribute_name == "state_bits")
        {
            if (!u_bits_overridden_)
            {
                state_format_.configure_width(static_cast<int>(param));
            }
        }
        else if (attribute_name == "param_bits")
        {
            const int bits = static_cast<int>(param);
            if (!alpha_bits_overridden_) alpha_format_.configure_width(bits);
            if (!bias_bits_overridden_) bias_format_.configure_width(bits);
        }
        else if (attribute_name == "state_int_bits")
        {
            state_format_.configure(
                    state_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "alpha_int_bits")
        {
            alpha_format_.configure(
                    alpha_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "bias_int_bits")
        {
            bias_format_.configure(
                    bias_format_.bits, static_cast<int>(param));
        }
        else if (attribute_name == "u_bits")
        {
            state_format_.configure_width(static_cast<int>(param));
            u_bits_overridden_ = true;
        }
        else if (attribute_name == "alpha_bits")
        {
            alpha_format_.configure_width(static_cast<int>(param));
            alpha_bits_overridden_ = true;
        }
        else if (attribute_name == "bias_bits")
        {
            bias_format_.configure_width(static_cast<int>(param));
            bias_bits_overridden_ = true;
        }
        else if (attribute_name == "drop_reset")
        {
            drop_reset_ = static_cast<bool>(param);
        }
    }

    void set_attribute_neuron(const size_t neuron_address,
            const std::string &attribute_name,
            const sanafe::ModelAttribute &param) override
    {
        ensure_neuron(neuron_address);
        Neuron &neuron = neurons_.at(neuron_address);
        if (attribute_name == "alpha")
        {
            neuron.alpha = std::clamp(attribute_as_double(param), alpha_min,
                    alpha_max);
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
        Neuron &neuron = neurons_.at(neuron_address);
        sanafe::PipelineResult output{};
        if (neuron.local_steps < neuron.start_delay)
        {
            neuron.local_steps++;
            output.status = sanafe::idle;
            return output;
        }
        neuron.local_steps++;
        const bool fired = arithmetic_ == "fixed" ?
                update_fixed(neuron, current_in.value_or(0.0)) :
                update_double(neuron, current_in.value_or(0.0));
        output.status = fired ? sanafe::fired : sanafe::updated;
        return output;
    }

    void reset() override
    {
        for (Neuron &neuron : neurons_)
        {
            neuron.potential = 0.0;
            neuron.potential_fixed = 0;
            neuron.spike = false;
            neuron.local_steps = 0;
            neuron.state_saturations = 0;
            neuron.summed_input_saturations = 0;
            neuron.drive_saturations = 0;
        }
    }

    double get_potential(const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const Neuron &neuron = neurons_.at(neuron_address);
        return arithmetic_ == "fixed" ?
                state_format_.dequantize(neuron.potential_fixed) :
                neuron.potential;
    }

    std::map<std::string, double> get_neuron_traces(
            const size_t neuron_address) override
    {
        ensure_neuron(neuron_address);
        const Neuron &neuron = neurons_.at(neuron_address);
        const uint64_t parameter_saturations =
                neuron.alpha_saturations + neuron.bias_saturations;
        const uint64_t dynamic_saturations = neuron.state_saturations +
                neuron.summed_input_saturations + neuron.drive_saturations;
        return {
                {"parameter_saturations",
                        static_cast<double>(parameter_saturations)},
                {"dynamic_saturations",
                        static_cast<double>(dynamic_saturations)},
                {"state_saturations",
                        static_cast<double>(neuron.state_saturations)},
                {"decay_parameter_saturations",
                        static_cast<double>(neuron.alpha_saturations)},
                {"gain_parameter_saturations", 0.0},
                {"bias_saturations",
                        static_cast<double>(neuron.bias_saturations)},
                {"summed_input_saturations",
                        static_cast<double>(
                                neuron.summed_input_saturations)},
                {"drive_saturations",
                        static_cast<double>(neuron.drive_saturations)},
        };
    }

private:
    static constexpr double alpha_min = 0.8187307530779818;
    static constexpr double alpha_max = 0.9607894391523232;

    struct Neuron
    {
        double alpha{alpha_min};
        double bias{0.0};
        double potential{0.0};
        int64_t alpha_fixed{0};
        int64_t bias_fixed{0};
        int64_t potential_fixed{0};
        int start_delay{0};
        int local_steps{0};
        bool spike{false};
        uint64_t state_saturations{0};
        uint64_t alpha_saturations{0};
        uint64_t bias_saturations{0};
        uint64_t summed_input_saturations{0};
        uint64_t drive_saturations{0};
    };

    std::string arithmetic_{"double"};
    FixedFormat state_format_{24, 4, 19, 1LL << 19, -(1LL << 23),
            (1LL << 23) - 1LL};
    FixedFormat alpha_format_{24, 0, 23, 1LL << 23, -(1LL << 23),
            (1LL << 23) - 1LL};
    FixedFormat bias_format_{24, 2, 21, 1LL << 21, -(1LL << 23),
            (1LL << 23) - 1LL};
    bool drop_reset_{false};
    bool u_bits_overridden_{false};
    bool alpha_bits_overridden_{false};
    bool bias_bits_overridden_{false};
    std::vector<Neuron> neurons_;

    void ensure_neuron(const size_t neuron_address)
    {
        if (neurons_.size() <= neuron_address)
        {
            neurons_.resize(neuron_address + 1UL);
        }
    }

    void quantize_parameters(Neuron &neuron) const
    {
        neuron.alpha_saturations = 0;
        neuron.bias_saturations = 0;
        neuron.alpha_fixed = alpha_format_.quantize(
                neuron.alpha, neuron.alpha_saturations);
        neuron.bias_fixed = bias_format_.quantize(
                neuron.bias, neuron.bias_saturations);
    }

    bool update_double(Neuron &neuron, const double input) const
    {
        const double reset = drop_reset_ ? 0.0 : (neuron.spike ? 1.0 : 0.0);
        neuron.potential = neuron.alpha * (neuron.potential - reset) +
                (1.0 - neuron.alpha) * (input + neuron.bias);
        neuron.spike = neuron.potential > 1.0;
        return neuron.spike;
    }

    int64_t multiply_param_state(const int64_t parameter,
            const int64_t state, const FixedFormat &parameter_format,
            uint64_t &counter) const
    {
        const int64_t product = parameter * state;
        return state_format_.saturate(round_divide_away_from_zero(
                product, parameter_format.scale), counter);
    }

    int64_t parameter_to_state(const int64_t parameter,
            const FixedFormat &parameter_format, uint64_t &counter) const
    {
        const int64_t numerator = parameter * state_format_.scale;
        return state_format_.saturate(round_divide_away_from_zero(
                numerator, parameter_format.scale), counter);
    }

    bool update_fixed(Neuron &neuron, const double input) const
    {
        const int64_t reset_amount =
                (!drop_reset_ && neuron.spike) ? state_format_.scale : 0LL;
        const int64_t reset = state_format_.saturate(
                neuron.potential_fixed - reset_amount,
                neuron.state_saturations);
        const int64_t input_fixed = state_format_.quantize(
                input, neuron.summed_input_saturations);
        const int64_t bias_state = parameter_to_state(
                neuron.bias_fixed, bias_format_, neuron.state_saturations);
        const int64_t drive = state_format_.saturate(
                input_fixed + bias_state, neuron.drive_saturations);
        const int64_t leak = multiply_param_state(
                neuron.alpha_fixed, reset, alpha_format_,
                neuron.state_saturations);
        const int64_t complement = alpha_format_.scale - neuron.alpha_fixed;
        const int64_t injected = multiply_param_state(
                complement, drive, alpha_format_, neuron.state_saturations);
        neuron.potential_fixed = state_format_.saturate(
                leak + injected, neuron.state_saturations);
        neuron.spike = neuron.potential_fixed > state_format_.scale;
        return neuron.spike;
    }
};

extern "C" sanafe::PipelineUnit *create_LIFGradedInput()
{
    return static_cast<sanafe::PipelineUnit *>(new LIFGradedInput());
}

extern "C" sanafe::PipelineUnit *create_LIFSynapse()
{
    return static_cast<sanafe::PipelineUnit *>(new LIFSynapse());
}

extern "C" sanafe::PipelineUnit *create_LIFSoma()
{
    return static_cast<sanafe::PipelineUnit *>(new LIFSoma());
}
