// Copyright (c) 2026 - The University of Texas at Austin
//  This work was produced under contract #2317831 to National Technology and
//  Engineering Solutions of Sandia, LLC which is under contract
//  No. DE-NA0003525 with the U.S. Department of Energy.
#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include "arch.hpp"
#include "mapped.hpp"
#include "pipeline.hpp"
#include "print.hpp"
#include "timestep.hpp"

void sanafe::validate_scaled_soma_energy_triplet(
        const std::map<std::string, ModelAttribute> &model_attributes)
{
    const bool uses_scaled_energy =
            model_attributes.find("energy_access_per_bit") !=
                    model_attributes.end() ||
            model_attributes.find("energy_update_per_op") !=
                    model_attributes.end();
    if (!uses_scaled_energy)
    {
        return;
    }

    for (const char *metric : {"energy_access_neuron", "energy_update_neuron",
                 "energy_spike_out"})
    {
        if (model_attributes.find(metric) == model_attributes.end())
        {
            throw std::invalid_argument(
                    "energy_access_per_bit and energy_update_per_op require "
                    "the legacy soma energy triplet: energy_access_neuron, "
                    "energy_update_neuron, and energy_spike_out (missing " +
                    std::string(metric) + ")");
        }
    }
}

void sanafe::PipelineUnit::check_implemented(
        const bool check_implements_synapse,
        const bool check_implements_dendrite,
        const bool check_implements_soma) const
{
    if (check_implements_synapse != implements_synapse)
    {
        const std::string error = check_implements_synapse ?
                "Unit does not support synapse functionality, remove from arch "
                "description's 'synapse' section" :
                "Unit supports synapse functionality but was not added to "
                "'synapse' hardware section. Add it or pick a different model.";
        INFO("Error: %s\n", error.c_str());
        throw std::runtime_error(error);
    }

    if (check_implements_dendrite != implements_dendrite)
    {
        const std::string error = check_implements_dendrite ?
                "Unit does not support dendrite functionality, remove from arch "
                "description's 'dendrite' section" :
                "Unit supports dendrite functionality but was not added to "
                "'dendrite' hardware section. Add it or pick a different model.";
        INFO("Error: %s\n", error.c_str());
        throw std::runtime_error(error);
    }

    if (check_implements_soma != implements_soma)
    {
        const std::string error = check_implements_soma ?
                "Unit does not support soma functionality, remove from arch "
                "description's 'soma' section" :
                "Unit supports soma functionality but was not added to "
                "'soma' hardware section. Add it or pick a different model.";
        INFO("Error: %s\n", error.c_str());
        throw std::runtime_error(error);
    }
}

size_t sanafe::PipelineUnit::add_connection(MappedConnection &con)
{
    // Add connection and update connection's address
    const MappedNeuron &pre_neuron = *(con.pre_neuron);
    const MappedNeuron &post_neuron = *(con.post_neuron);

    // TODO: we track this in the synapse but not the dendrite h/w?

    // Allow the implemented h/w unit to add its own tracking for each
    //  connection if needed
    con.mapped_synapse_hw_address = connection_count;
    track_connection(
            con.mapped_synapse_hw_address, pre_neuron.id, post_neuron.id);

    is_used = true;
    connection_count++;

    return con.mapped_synapse_hw_address;
}

size_t sanafe::PipelineUnit::add_neuron()
{
    neuron_count++;
    is_used = true;

    return (neuron_count - 1);
}

sanafe::PipelineResult sanafe::PipelineUnit::process(Timestep &ts,
        MappedNeuron &n, std::optional<MappedConnection *> con,
        const PipelineResult &input)
{
    TRACE2(CHIP, "Updating nid:%zu (ts:%ld)\n", n.id, ts.timestep);
    // Process inputs
    PipelineResult output = process_input_fn(ts, n, con, input);

    // Post-processing on outputs
    process_output_fn(n, con, output);

#ifndef NDEBUG
    check_outputs(n, output);
#endif
    energy += output.energy.value_or(0.0);
    latency += output.energy.value_or(0.0);

    return output;
}

void sanafe::PipelineUnit::check_outputs(
        const MappedNeuron & /*n*/, const PipelineResult &result) const
{
    // Check the hw returns a valid value for the next unit to process
    if (implements_soma && result.status == neuron_state_unset)
    {
        throw std::runtime_error("Soma output; should return valid "
                                 "neuron state.");
    }
    if (!implements_soma && (implements_synapse || implements_dendrite) &&
            !result.current.has_value())
    {
        throw std::runtime_error("Synaptic or dendritic output; should return "
                                 "synaptic/dendritic current");
    }
}

bool sanafe::PipelineUnit::check_attribute(const std::string &attribute_name)
{
    if (supported_attributes.find(attribute_name) ==
                    supported_attributes.end() &&
            (attribute_warnings < max_attribute_warnings))
    {
        INFO("Warning: Attribute (%s) not supported by model: %s, may be "
             "ignored.\nEither remove this attribute from the SNN/Architecture "
             "description file, be more specific which hardware requires it "
             "(using synapse/dendrite/soma sections), or register the "
             "attribute in the constructor to suppress this warning. To "
             "disable these warnings, set max_attribute_warnings to 0\n",
                attribute_name.c_str(), name.c_str());
        attribute_warnings++;
        if (attribute_warnings == max_attribute_warnings)
        {
            INFO("Warning: Reached max attribute warnings (%ld) for this h/w "
                 "unit and future warnings will be suppressed. To print all, "
                 "rebuild and increase PipelineUnit::max_attribute_warnings\n",
                    max_attribute_warnings);
        }
        return false;
    }

    return true;
}

std::string sanafe::PipelineUnit::get_attribute_help(
        const std::string &attribute_name) const
{
    std::string help;
    if (supported_attributes.find(attribute_name) == supported_attributes.end())
    {
        help = "Attribute (" + attribute_name + ") is not supported.\n";
    }
    else
    {
        help = supported_attributes.at(attribute_name);
    }

    return help;
}

double sanafe::PipelineUnit::get_soma_access_energy() const
{
    if (energy_access_per_bit.has_value())
    {
        return neuron_bits.value() * energy_access_per_bit.value();
    }
    if (default_soma_energy_metrics.has_value())
    {
        return default_soma_energy_metrics->energy_access_neuron;
    }
    throw std::logic_error("Soma access energy is not configured");
}

double sanafe::PipelineUnit::get_soma_update_energy() const
{
    if (energy_update_per_op.has_value())
    {
        return n_update_ops.value() * energy_update_per_op.value();
    }
    if (default_soma_energy_metrics.has_value())
    {
        return default_soma_energy_metrics->energy_update_neuron;
    }
    throw std::logic_error("Soma update energy is not configured");
}

void sanafe::PipelineUnit::set_attributes_hw(
        std::string unit_name, const ModelInfo &model_info)
{
    model_attributes = model_info.model_attributes;
    plugin_lib = model_info.plugin_library_path;
    name = std::move(unit_name);
    log_energy = model_info.log_energy;
    log_latency = model_info.log_latency;
    update_every_timestep = model_info.update_every_timestep;

    set_memory_energy_attributes();
    synapse_set_default_attributes();
    dendrite_set_default_attributes();
    soma_set_default_attributes();

    // Finally, forward all attributes from the architecture description to the
    //  model. This might be useful if you want to define any additional
    //  model-specific attributes here, e.g., fault-rate or maximum memory size.
    //  Note that it isn't required for the model to handle any h/w attributes,
    //  like it is with SNN/neuron attributes.
    for (auto &[key, attribute] : model_attributes)
    {
        check_attribute(key);
        set_attribute_hw(key, attribute);
    }
}

void sanafe::PipelineUnit::set_memory_energy_attributes()
{
    auto parse_size = [this](const std::string &name, const bool allow_zero)
            -> std::optional<size_t> {
        const auto attribute = model_attributes.find(name);
        if (attribute == model_attributes.end())
        {
            return std::nullopt;
        }
        int value = 0;
        try
        {
            value = static_cast<int>(attribute->second);
        }
        catch (const std::bad_variant_access &)
        {
            throw std::invalid_argument(name + " must be an integer");
        }
        if (value < 0 || (!allow_zero && value == 0))
        {
            throw std::invalid_argument(name +
                    (allow_zero ? " must be non-negative" :
                                  " must be greater than zero"));
        }
        return static_cast<size_t>(value);
    };
    auto parse_energy = [this](const std::string &name)
            -> std::optional<double> {
        const auto attribute = model_attributes.find(name);
        if (attribute == model_attributes.end())
        {
            return std::nullopt;
        }
        const double value = static_cast<double>(attribute->second);
        if (value < 0.0)
        {
            throw std::invalid_argument(name + " must be non-negative");
        }
        return value;
    };

    neuron_bits = parse_size("neuron_bits", true);
    n_update_ops = parse_size("n_update_ops", true);
    const auto parsed_weight_bits = parse_size("weight_bits", false);
    if (parsed_weight_bits.has_value())
    {
        weight_bits = static_cast<int>(parsed_weight_bits.value());
    }
    energy_access_per_bit = parse_energy("energy_access_per_bit");
    energy_update_per_op = parse_energy("energy_update_per_op");

    if (energy_access_per_bit.has_value() && !neuron_bits.has_value())
    {
        throw std::invalid_argument(
                "energy_access_per_bit requires neuron_bits");
    }
    if (energy_update_per_op.has_value() && !n_update_ops.has_value())
    {
        throw std::invalid_argument(
                "energy_update_per_op requires n_update_ops");
    }
    validate_scaled_soma_energy_triplet(model_attributes);
}

void sanafe::PipelineUnit::synapse_set_default_attributes()
{
    if (model_attributes.find("energy_process_spike") != model_attributes.end())
    {
        default_energy_process_spike =
                static_cast<double>(model_attributes["energy_process_spike"]);
    }
    if (model_attributes.find("latency_process_spike") !=
            model_attributes.end())
    {
        default_latency_process_spike =
                static_cast<double>(model_attributes["latency_process_spike"]);
    }
}

void sanafe::PipelineUnit::dendrite_set_default_attributes()
{
    if (model_attributes.find("energy_update") != model_attributes.end())
    {
        default_energy_update =
                static_cast<double>(model_attributes["energy_update"]);
    }
    if (model_attributes.find("latency_update") != model_attributes.end())
    {
        default_latency_update =
                static_cast<double>(model_attributes["latency_update"]);
    }
}

void sanafe::PipelineUnit::soma_set_default_attributes()
{
    // Lambda for finding keys later
    auto key_exists = [this](const std::string &key) {
        return model_attributes.find(key) != model_attributes.end();
    };

    // Soma energy attributes
    const std::set<std::string> energy_metric_names{
            "energy_access_neuron", "energy_update_neuron", "energy_spike_out"};
    const bool parse_energy_metrics = std::any_of(
            energy_metric_names.begin(), energy_metric_names.end(), key_exists);
    if (parse_energy_metrics)
    {
        for (const auto &metric : energy_metric_names)
        {
            if (!key_exists(metric))
            // cppcheck-suppress useStlAlgorithm
            {
                const std::string error = "Metric not defined: " + metric;
                INFO("Error: %s\n", error.c_str());
                throw std::invalid_argument(error);
            }
        }
        SomaEnergyMetrics energy_metrics;
        energy_metrics.energy_access_neuron =
                static_cast<double>(model_attributes["energy_access_neuron"]);
        energy_metrics.energy_update_neuron =
                static_cast<double>(model_attributes["energy_update_neuron"]);
        energy_metrics.energy_spike_out =
                static_cast<double>(model_attributes["energy_spike_out"]);
        default_soma_energy_metrics = energy_metrics;
    }

    // Soma latency attributes
    const std::set<std::string> latency_metric_names{"latency_access_neuron",
            "latency_update_neuron", "latency_spike_out"};
    const bool parse_latency_metrics = std::any_of(latency_metric_names.begin(),
            latency_metric_names.end(), key_exists);
    if (parse_latency_metrics)
    {
        for (const auto &metric : latency_metric_names)
        {
            if (!key_exists(metric))
            // cppcheck-suppress useStlAlgorithm
            {
                const std::string error = "Missing metric: " + metric;
                INFO("Error: %s\n", error.c_str());
                throw std::invalid_argument(error);
            }
        }
        SomaLatencyMetrics latency_metrics;
        latency_metrics.latency_access_neuron =
                static_cast<double>(model_attributes["latency_access_neuron"]);
        latency_metrics.latency_update_neuron =
                static_cast<double>(model_attributes["latency_update_neuron"]);
        latency_metrics.latency_spike_out =
                static_cast<double>(model_attributes["latency_spike_out"]);
        default_soma_latency_metrics = latency_metrics;
    }
}

sanafe::BufferPosition sanafe::pipeline_parse_buffer_pos_str(
        const std::string &buffer_pos_str, const bool buffer_inside_unit)
{
    BufferPosition buffer_pos{buffer_before_dendrite_unit};
    // H/w either has SANA-FE insert and manage a time-step buffer on the h/w
    //  unit's inputs (before the unit), or can assume that the unit manages its
    //  own state that is internally buffered over consecutive time-steps e.g.,
    //  using a double buffer

    if (buffer_pos_str == "dendrite")
    {
        if (buffer_inside_unit)
        {
            buffer_pos = buffer_inside_dendrite_unit;
        }
        else
        {
            buffer_pos = buffer_before_dendrite_unit;
        }
    }
    else if (buffer_pos_str == "soma")
    {
        if (buffer_inside_unit)
        {
            buffer_pos = buffer_inside_soma_unit;
        }
        else
        {
            buffer_pos = buffer_before_soma_unit;
        }
    }
    else if (buffer_pos_str == "axon_out")
    {
        buffer_pos = buffer_before_axon_out_unit;
    }
    else
    {
        INFO("Error: Buffer position %s not supported", buffer_pos_str.c_str());
        throw std::invalid_argument("Error: Buffer position not supported");
    }

    return buffer_pos;
}
