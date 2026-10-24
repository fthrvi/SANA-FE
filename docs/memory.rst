Memory-aware cores
==================

Core memory budgets are opt-in. Architectures without ``memory_bits`` retain
the existing count-only mapping behavior and fixed soma energy model.

Core attributes
---------------

``memory_bits`` is the core budget in bits. ``memory_mode`` accepts ``split``
or ``unified`` and defaults to ``split``. The existing
``max_neurons_supported`` count remains an independent upper bound.

In split mode a mapped neuron is charged its selected soma unit's
``neuron_bits``. In unified mode it is additionally charged ``weight_bits``
for every incoming connection, using the synapse hardware selected by that
connection. ``weight_bits`` defaults to 8 when omitted. Mapping fails before
the neuron is installed if either the count or memory limit would be exceeded;
the error identifies the core and the limiting count or bit charge.

``neuron_bits`` is a per-soma-hardware-unit attribute. Every soma unit that
can receive a mapped neuron must define it when its core has ``memory_bits``
enabled, including a soma whose model is ``input``. Input neurons consume the
same core budget as other mapped neurons.

Neurons are packed greedily in mapping order. For a uniform fan-in and one
soma representation, capacity is ``floor(memory_bits / per_neuron_charge)``.
With mixed soma widths or fan-ins, that quotient is not a general capacity
formula: placement succeeds until the next neuron in mapping order would
exceed the remaining budget.

.. code-block:: yaml

   core:
     - name: memory_core
       attributes:
         buffer_position: soma
         max_neurons_supported: 1024
         memory_bits: 1572864
         memory_mode: unified
       soma:
         - name: lif
           attributes:
             model: leaky_integrate_fire
             neuron_bits: 49
             n_update_ops: 1
             energy_access_neuron: 51.2e-12
             energy_update_neuron: 21.6e-12
             energy_spike_out: 69.3e-12
             latency_access_neuron: 6.0e-9
             latency_update_neuron: 3.7e-9
             latency_spike_out: 30.0e-9
       synapse:
         - name: weights
           attributes:
             model: current_based
             weight_bits: 8
             energy_process_spike: 35.5e-12
             latency_process_spike: 3.8e-9

Energy scaling
--------------

A soma may define ``energy_access_per_bit`` and/or
``energy_update_per_op``. These replace the corresponding fixed access and
update terms at run time:

.. code-block:: text

   access energy = neuron_bits * energy_access_per_bit
   update energy = n_update_ops * energy_update_per_op

If either scaling attribute is present, the legacy soma energy triplet
(``energy_access_neuron``, ``energy_update_neuron``, and
``energy_spike_out``) is required and is validated while parsing the
architecture. It supplies spike energy and the fallback for either term whose
scaling attribute is omitted. Latency accounting is unchanged. For the 49-bit
LIF calibration,
``energy_access_per_bit = 51.2e-12 / 49`` and
``energy_update_per_op = 21.6e-12`` with ``n_update_ops = 1`` reproduce the
stock 51.2 pJ access and 21.6 pJ update costs.

Python API
----------

Programmatic core construction accepts ``memory_bits`` and ``memory_mode`` as
optional keyword arguments. The resulting ``Core`` exposes
``max_neurons_supported``, ``memory_bits``, and ``memory_mode`` as read-only
properties. Hardware-unit memory and energy attributes are supplied in the
same model-attribute dictionaries used by architecture YAML.

Lava backend limitation
-----------------------

The automatic greedy placement in ``sanafe.lava`` currently considers only
``max_neurons_supported``. It does not estimate ``neuron_bits`` or incoming
synaptic weight storage. A memory-constrained architecture can therefore be
overfilled during conversion and later rejected by ``SpikingChip.load``.
Use explicit placement (or an architecture without ``memory_bits``) for Lava
conversion until the backend has model- and fan-in-aware placement.
