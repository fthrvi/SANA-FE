// Test-only C ABI bridge for exercising the compiled LIFSoma plug-in without
// a SANA-FE Python build. This does not exercise mapping or synapse delivery.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <optional>
#include <stdexcept>
#include <string>

#include "attribute.hpp"
#include "pipeline.hpp"

using Factory = sanafe::PipelineUnit *(*)();

template <typename T> sanafe::ModelAttribute attribute(T value)
{
    sanafe::ModelAttribute result{};
    result.value = value;
    return result;
}

extern "C" int lif_run_layer(const char *library, const char *mode,
        int state_bits, int state_int_bits, int param_bits,
        int alpha_int_bits, int bias_int_bits, int drop_reset,
        const double *alpha, const double *bias, const double *current,
        int timesteps, int neurons, uint8_t *spikes,
        double *parameter_saturations, double *dynamic_saturations,
        double *class_saturations)
{
    try
    {
        void *handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr)
        {
            return 1;
        }
        auto factory =
                reinterpret_cast<Factory>(dlsym(handle, "create_LIFSoma"));
        if (factory == nullptr)
        {
            dlclose(handle);
            return 2;
        }
        sanafe::PipelineUnit *unit = factory();
        unit->set_attribute_hw("arithmetic", attribute(std::string(mode)));
        unit->set_attribute_hw("state_bits", attribute(state_bits));
        unit->set_attribute_hw(
                "state_int_bits", attribute(state_int_bits));
        unit->set_attribute_hw("param_bits", attribute(param_bits));
        unit->set_attribute_hw(
                "alpha_int_bits", attribute(alpha_int_bits));
        unit->set_attribute_hw("bias_int_bits", attribute(bias_int_bits));
        unit->set_attribute_hw("drop_reset", attribute(drop_reset != 0));
        for (int neuron = 0; neuron < neurons; neuron++)
        {
            unit->set_attribute_neuron(
                    neuron, "alpha", attribute(alpha[neuron]));
            unit->set_attribute_neuron(
                    neuron, "bias", attribute(bias[neuron]));
        }
        unit->reset();
        for (int timestep = 0; timestep < timesteps; timestep++)
        {
            for (int neuron = 0; neuron < neurons; neuron++)
            {
                const auto result = unit->update(neuron,
                        std::optional<double>{
                                current[timestep * neurons + neuron]},
                        timestep);
                spikes[timestep * neurons + neuron] =
                        result.status == sanafe::fired ? 1 : 0;
            }
        }
        *parameter_saturations = 0.0;
        *dynamic_saturations = 0.0;
        for (int index = 0; index < 6; index++)
        {
            class_saturations[index] = 0.0;
        }
        for (int neuron = 0; neuron < neurons; neuron++)
        {
            const auto traces = unit->get_neuron_traces(neuron);
            *parameter_saturations += traces.at("parameter_saturations");
            *dynamic_saturations += traces.at("dynamic_saturations");
            class_saturations[0] += traces.at("state_saturations");
            class_saturations[1] +=
                    traces.at("decay_parameter_saturations");
            class_saturations[2] +=
                    traces.at("gain_parameter_saturations");
            class_saturations[3] += traces.at("bias_saturations");
            class_saturations[4] +=
                    traces.at("summed_input_saturations");
            class_saturations[5] += traces.at("drive_saturations");
        }
        delete unit;
        dlclose(handle);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "LIF soma bridge: %s\n", error.what());
        return 3;
    }
}
