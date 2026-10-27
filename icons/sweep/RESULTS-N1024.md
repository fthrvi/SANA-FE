# N1024 SANA-FE headline

## Scope and timing decision

The first completed run was `LIF-N1024-s9-lr0.01-d0.25` in unified mode: 7762.5 s wall time for all 2,264 SHD test samples. Linear projection for 20 eligible checkpoint/mode runs at six workers was 7.19 h, so the run set is **all eligible seeds**.

The two excluded inputs are recorded as `never_learned`: `adLIF-N1024-s15` (training test accuracy 0.0561474) and `adLIF-N1024-s17` (0.0524384).

Every N1024 row uses the complete 2,264-example SHD test set. Existing N512 headline rows use the reviewed 100-example stratified set; they are included only as the requested adjacent baseline.

## Accuracy and energy

Values are mean ± sample SD across non-collapsed completed seeds. Energy is joules per inference.

| Width | Type | Mode | n | Chip accuracy | GPU zero-init | Energy total | Synapse | Soma | Network | Float64 argmax |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | LIF | unified | 3 | 0.87666667 ± 0.0153 | — | 0.00014444132 ± 3.25e-06 | 0.00012430324 ± 3.2e-06 | 1.9070877e-05 ± 1.88e-08 | 1.067201e-06 ± 3.9e-08 | 1 ± 0 |
| 512 | LIF | split49 | 3 | 0.87666667 ± 0.0153 | — | 0.00014413323 ± 3.23e-06 | 0.00012430324 ± 3.2e-06 | 1.9070877e-05 ± 1.88e-08 | 7.591142e-07 ± 1.95e-08 | 1 ± 0 |
| 512 | SiLIF | unified | 3 | 0.89666667 ± 0.0252 | — | 0.00012006182 ± 2.48e-06 | 0.00010031698 ± 2.44e-06 | 1.8970607e-05 ± 1.21e-08 | 7.7423499e-07 ± 2.98e-08 | 1 ± 0 |
| 512 | SiLIF | split49 | 3 | 0.89666667 ± 0.0252 | — | 0.00012051285 ± 2.48e-06 | 0.00010031698 ± 2.44e-06 | 1.8970607e-05 ± 1.21e-08 | 1.2252624e-06 ± 2.98e-08 | 1 ± 0 |
| 512 | adLIF | unified | 2 | 0.93 ± 0.0141 | — | 0.00065655886 ± 7.54e-06 | 0.00062808595 ± 7.39e-06 | 2.1252558e-05 ± 6.01e-08 | 7.2203569e-06 ± 9.03e-08 | 0.995 ± 0.00707 |
| 512 | adLIF | split49 | 2 | 0.93 ± 0.0141 | — | 0.00065700989 ± 7.54e-06 | 0.00062808595 ± 7.39e-06 | 2.1252558e-05 ± 6.01e-08 | 7.6713843e-06 ± 9.03e-08 | 0.995 ± 0.00707 |
| 512 | CSiLIF | unified | 3 | 0.91 ± 0.01 | — | 0.00052616761 ± 2.05e-05 | 0.00049829056 ± 2.02e-05 | 2.2242003e-05 ± 1.03e-07 | 5.6350478e-06 ± 2.46e-07 | 1 ± 0 |
| 512 | CSiLIF | split49 | 3 | 0.91 ± 0.01 | — | 0.0005235756 ± 2.04e-05 | 0.00049829056 ± 2.02e-05 | 2.2242003e-05 ± 1.03e-07 | 3.0430376e-06 ± 1.23e-07 | 1 ± 0 |
| 1024 | LIF | unified | 3 | 0.89075383 ± 0.0135 | — | 0.00031459234 ± 9.68e-07 | 0.00027393058 ± 9.54e-07 | 3.7909885e-05 ± 5.29e-09 | 2.751876e-06 ± 1.75e-08 | 1 ± 0 |
| 1024 | LIF | split49 | 3 | 0.89075383 ± 0.0135 | — | 0.00031267691 ± 9.53e-07 | 0.00027393058 ± 9.54e-07 | 3.7909885e-05 ± 5.29e-09 | 8.3644076e-07 ± 2.91e-09 | 1 ± 0 |
| 1024 | SiLIF | unified | 3 | 0.89266784 ± 0.00426 | — | 0.00027285681 ± 4.31e-06 | 0.0002329921 ± 4.22e-06 | 3.7862869e-05 ± 1.36e-08 | 2.0018476e-06 ± 7.74e-08 | 1 ± 0 |
| 1024 | SiLIF | split49 | 3 | 0.89266784 ± 0.00426 | — | 0.00027298927 ± 4.27e-06 | 0.0002329921 ± 4.22e-06 | 3.7862869e-05 ± 1.36e-08 | 2.1343081e-06 ± 3.87e-08 | 1 ± 0 |
| 1024 | adLIF | unified | 1 | 0.93816254 ± 0 | — | 0.0021193059 ± 0 | 0.0020419949 ± 0 | 4.2166617e-05 ± 0 | 3.514434e-05 ± 0 | 0.9889576 ± 0 |
| 1024 | adLIF | split49 | 1 | 0.93816254 ± 0 | — | 0.0021028671 ± 0 | 0.0020419949 ± 0 | 4.2166617e-05 ± 0 | 1.8705554e-05 ± 0 | 0.9889576 ± 0 |
| 1024 | CSiLIF | unified | 3 | 0.94331567 ± 0.00334 | — | 0.0018777107 ± 9.62e-05 | 0.0018025595 ± 9.43e-05 | 4.43936e-05 ± 2.08e-07 | 3.0757676e-05 ± 1.73e-06 | 0.9995583 ± 0.000442 |
| 1024 | CSiLIF | split49 | 3 | 0.94331567 ± 0.00334 | — | 0.0018579612 ± 9.5e-05 | 0.0018025595 ± 9.43e-05 | 4.43936e-05 ± 2.08e-07 | 1.1008148e-05 ± 5.76e-07 | 0.9995583 ± 0.000442 |

No N1024 GPU artifact is explicitly zero-initialized. The archived `gpu-h100-n1024-as-is-*` measurements identify their code path as CPU random state initialization, so they are not relabelled here.

## Mapping and split-49 binding

| Width | Type | Mode | Input cores | Hidden-0 cores | Hidden-1 cores | Hidden binding | Max neurons/core observed |
|---:|---|---|---:|---:|---:|---|---:|
| 512 | LIF | unified | 1 ± 0 | 1 ± 0 | 2 ± 0 | count/memory | 512 |
| 512 | LIF | split49 | 1 ± 0 | 1 ± 0 | 1 ± 0 | memory | 512 |
| 512 | SiLIF | unified | 1 ± 0 | 1 ± 0 | 2 ± 0 | count/memory | 512 |
| 512 | SiLIF | split49 | 1 ± 0 | 2 ± 0 | 2 ± 0 | memory | 460 |
| 512 | adLIF | unified | 1 ± 0 | 1 ± 0 | 2 ± 0 | count/memory | 512 |
| 512 | adLIF | split49 | 1 ± 0 | 2 ± 0 | 2 ± 0 | memory | 460 |
| 512 | CSiLIF | unified | 1 ± 0 | 1 ± 0 | 2 ± 0 | count/memory | 512 |
| 512 | CSiLIF | split49 | 1 ± 0 | 1 ± 0 | 1 ± 0 | memory | 512 |
| 1024 | LIF | unified | 1 ± 0 | 1 ± 0 | 6 ± 0 | count/memory | 1024 |
| 1024 | LIF | split49 | 1 ± 0 | 1 ± 0 | 1 ± 0 | memory | 1024 |
| 1024 | SiLIF | unified | 1 ± 0 | 1 ± 0 | 6 ± 0 | count/memory | 1024 |
| 1024 | SiLIF | split49 | 1 ± 0 | 3 ± 0 | 3 ± 0 | memory | 460 |
| 1024 | adLIF | unified | 1 ± 0 | 1 ± 0 | 6 ± 0 | count/memory | 1024 |
| 1024 | adLIF | split49 | 1 ± 0 | 3 ± 0 | 3 ± 0 | memory | 460 |
| 1024 | CSiLIF | unified | 1 ± 0 | 1 ± 0 | 6 ± 0 | count/memory | 1024 |
| 1024 | CSiLIF | split49 | 1 ± 0 | 2 ± 0 | 2 ± 0 | memory | 517 |

At N1024 in split-49, the hidden-core capacities are expected to be LIF 1,024, C-SiLIF 517, and adLIF/SiLIF 460 neurons. The observed full-core counts above confirm the memory charge; LIF is classified memory-bound at equality with the 1,024-neuron count cap.

## Reproduction

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 icons/sweep/n1024.py first --name LIF-N1024-s9-lr0.01-d0.25 --mode unified
python3 icons/sweep/n1024.py run --jobs 6
python3 icons/sweep/n1024.py summarize
python3 -m pytest -q icons/sweep/test_sweep.py icons/sweep/test_n1024.py
ctest --test-dir build --output-on-failure -j6
```

Long-running invocations were launched with `setsid nohup`; logs are under `icons/sweep/results-n1024/logs/`. Per-run JSON contains the exact command, checkpoint and architecture hashes, accuracy, energy breakdown, mapping/core binding, precision, saturation events, float64 agreement, and wall-time fields inherited from the reviewed headline runner.

## Verification

The complete log is `icons/sweep/results-n1024/logs/tests.log`.

```text
$ /usr/bin/python3 -m pytest -q icons/sweep/test_sweep.py icons/sweep/test_n1024.py
.......................                                                  [100%]
23 passed in 4.76s
[./src/arch.cpp:134:load_arch()] Loading architecture from file: /tmp/pytest-of-user/pytest-3467/test_tiny_real_sanafe_split_en0/LIF-N64-s9-lr0.01-d0.25.arch.yaml
[./src/yaml_arch.cpp:634:description_parse_arch_file_yaml()] Loading YAML information from file.
[./src/yaml_arch.cpp:638:description_parse_arch_file_yaml()] YAML information loaded from file.
[./src/yaml_arch.cpp:554:yaml_parse_sync_delay_table()] Setting (4) sync latency values 
[./src/arch.cpp:134:load_arch()] Loading architecture from file: /tmp/pytest-of-user/pytest-3467/test_tiny_real_sanafe_split_en0/LIF-N64-s9-lr0.01-d0.25.arch.yaml
[./src/yaml_arch.cpp:634:description_parse_arch_file_yaml()] Loading YAML information from file.
[./src/yaml_arch.cpp:638:description_parse_arch_file_yaml()] YAML information loaded from file.
[./src/yaml_arch.cpp:554:yaml_parse_sync_delay_table()] Setting (4) sync latency values 
[./src/chip.cpp:69:SpikingChip()] Initializing simulation.
[./src/plugins.cpp:106:plugin_init_hw()] Loading plugin:./build/plugins/liblif_soma.so
[./src/plugins.cpp:116:plugin_init_hw()] Loading function: create_LIFSynapse
[./src/plugins.cpp:130:plugin_init_hw()] Loaded plugin symbols for LIFSynapse.
[./src/plugins.cpp:106:plugin_init_hw()] Loading plugin:./build/plugins/liblif_soma.so
[./src/plugins.cpp:116:plugin_init_hw()] Loading function: create_LIFSoma
[./src/plugins.cpp:130:plugin_init_hw()] Loaded plugin symbols for LIFSoma.
[./src/plugins.cpp:106:plugin_init_hw()] Loading plugin:./build/plugins/liblif_soma.so
[./src/plugins.cpp:116:plugin_init_hw()] Loading function: create_LIFGradedInput
[./src/plugins.cpp:130:plugin_init_hw()] Loaded plugin symbols for LIFGradedInput.
[./src/chip.cpp:153:clear_hw()] Cleared programmed h/w
[./src/chip.cpp:238:map_neurons()] Total neurons to map: 268
[./src/chip.cpp:1382:sim_print_axon_summary()] ** Mapping summary **
[./src/chip.cpp:1403:sim_print_axon_summary()] Total cores: 8
[./src/chip.cpp:1404:sim_print_axon_summary()] Average in map count: 25.500000
[./src/chip.cpp:1406:sim_print_axon_summary()] Average out map count: 25.500000
exit=0 wall_seconds=6.123

$ ctest --test-dir build --output-on-failure -j6
Test project ./build
        Start   4: icons_gatefix_fixed_mode
        Start   2: lif_autorange
        Start   3: icons_combined_memory_smoke
        Start  64: MemoryAwareCoreTest.RealYamlSplit49BitRowMaps1024LifNeurons
        Start  63: MemoryAwareCoreTest.RealYamlUnifiedLifCapacityIs278PerCore
        Start  54: MemoryAwareCoreTest.CapacityMatchesPinnedAnalyticModelMatrix
  1/170 Test  #54: MemoryAwareCoreTest.CapacityMatchesPinnedAnalyticModelMatrix ................   Passed    0.05 sec
        Start 165: YamlSnnTest.SerializeNeuronRuns_MultipleRuns
  2/170 Test  #63: MemoryAwareCoreTest.RealYamlUnifiedLifCapacityIs278PerCore ..................   Passed    0.05 sec
        Start 124: YamlSnnTest.SerializeNetworkToYaml
  3/170 Test #165: YamlSnnTest.SerializeNeuronRuns_MultipleRuns ................................   Passed    0.00 sec
        Start   1: lif_gatefix_fixed_mode
  4/170 Test #124: YamlSnnTest.SerializeNetworkToYaml ..........................................   Passed    0.00 sec
        Start  65: MemoryAwareCoreTest.LifCalibrationReproducesStockEnergyExactly
  5/170 Test  #65: MemoryAwareCoreTest.LifCalibrationReproducesStockEnergyExactly ..............   Passed    0.00 sec
        Start   5: TestAccumulatorModel.IntegratesCurrent
  6/170 Test   #1: lif_gatefix_fixed_mode ......................................................   Passed    0.00 sec
        Start  55: MemoryAwareCoreTest.WeightWidthMutationOnlyChangesUnifiedCapacity
  7/170 Test   #5: TestAccumulatorModel.IntegratesCurrent ......................................   Passed    0.00 sec
        Start 163: YamlSnnTest.WriteNetwork_EmptyNetworkName
  8/170 Test  #55: MemoryAwareCoreTest.WeightWidthMutationOnlyChangesUnifiedCapacity ...........   Passed    0.00 sec
        Start 166: YamlSnnTest.WriteNetwork_PreservesOtherSections
  9/170 Test #163: YamlSnnTest.WriteNetwork_EmptyNetworkName ...................................   Passed    0.00 sec
        Start 151: YamlSnnTest.ParseNetworkFile_MissingNetworkSection
 10/170 Test #166: YamlSnnTest.WriteNetwork_PreservesOtherSections .............................   Passed    0.00 sec
        Start  66: MemoryAwareCoreTest.UpdateEnergyScalesByOperationCount
 11/170 Test #151: YamlSnnTest.ParseNetworkFile_MissingNetworkSection ..........................   Passed    0.00 sec
        Start  67: MemoryAwareCoreTest.ScaledEnergyRequiresLegacyTriplet
 12/170 Test  #66: MemoryAwareCoreTest.UpdateEnergyScalesByOperationCount ......................   Passed    0.00 sec
        Start 141: YamlSnnTest.ParseMappingSection_InvalidNeuronGroup
 13/170 Test  #64: MemoryAwareCoreTest.RealYamlSplit49BitRowMaps1024LifNeurons .................   Passed    0.06 sec
        Start 167: YamlSnnTest.WriteMappings_PreservesNetworkSection
 14/170 Test  #67: MemoryAwareCoreTest.ScaledEnergyRequiresLegacyTriplet .......................   Passed    0.00 sec
        Start 152: YamlSnnTest.ParseNetworkFile_MissingMappingsSection
 15/170 Test #141: YamlSnnTest.ParseMappingSection_InvalidNeuronGroup ..........................   Passed    0.00 sec
        Start 109: YamlArchTest.LoadArchFromFile_ValidFile
 16/170 Test #167: YamlSnnTest.WriteMappings_PreservesNetworkSection ...........................   Passed    0.00 sec
        Start 110: YamlArchTest.LoadArchFromFile_VerifiesNestedStructure
 17/170 Test #152: YamlSnnTest.ParseNetworkFile_MissingMappingsSection .........................   Passed    0.00 sec
        Start 159: YamlSnnTest.ParseMapping_MultipleEntriesThrows
 18/170 Test #109: YamlArchTest.LoadArchFromFile_ValidFile .....................................   Passed    0.00 sec
        Start 153: YamlSnnTest.ParseNetworkFile_InvalidTopLevelFormat
 19/170 Test #110: YamlArchTest.LoadArchFromFile_VerifiesNestedStructure .......................   Passed    0.00 sec
        Start 142: YamlSnnTest.ParseMappingSection_OutOfBoundsTile
 20/170 Test #159: YamlSnnTest.ParseMapping_MultipleEntriesThrows ..............................   Passed    0.00 sec
        Start 168: YamlSnnTest.ParseMapping_AllNeuronsInGroup
 21/170 Test #153: YamlSnnTest.ParseNetworkFile_InvalidTopLevelFormat ..........................   Passed    0.00 sec
        Start 158: YamlSnnTest.ParseMappingSection_NotSequenceThrows
 22/170 Test #142: YamlSnnTest.ParseMappingSection_OutOfBoundsTile .............................   Passed    0.00 sec
        Start  61: MemoryAwareCoreTest.FanInIsCreditedToActualPostNeuron
 23/170 Test #168: YamlSnnTest.ParseMapping_AllNeuronsInGroup ..................................   Passed    0.00 sec
        Start   6: TestAccumulatorModel.AccumulatesChargeOverTime
 24/170 Test #158: YamlSnnTest.ParseMappingSection_NotSequenceThrows ...........................   Passed    0.00 sec
        Start 150: YamlSnnTest.ParseNetworkFile_FileNotOpen
 25/170 Test  #61: MemoryAwareCoreTest.FanInIsCreditedToActualPostNeuron .......................   Passed    0.00 sec
        Start 143: YamlSnnTest.ParseMappingSection_NeuronRange
 26/170 Test   #6: TestAccumulatorModel.AccumulatesChargeOverTime ..............................   Passed    0.00 sec
        Start  68: TestMultiTapModel1D.TapsZeroThrows
 27/170 Test #150: YamlSnnTest.ParseNetworkFile_FileNotOpen ....................................   Passed    0.00 sec
        Start 154: YamlSnnTest.WriteMappings_NeuronNotMapped
 28/170 Test #143: YamlSnnTest.ParseMappingSection_NeuronRange .................................   Passed    0.00 sec
        Start  15: BasicInputTest.ValidFile
 29/170 Test  #68: TestMultiTapModel1D.TapsZeroThrows ..........................................   Passed    0.00 sec
        Start  60: MemoryAwareCoreTest.FanInRejectsOneBitSmallerBudgetWithChargeDetails
 30/170 Test #154: YamlSnnTest.WriteMappings_NeuronNotMapped ...................................   Passed    0.00 sec
        Start  59: MemoryAwareCoreTest.FanInExactlyFillsBudgetWithExplicitWideSynapse
 31/170 Test  #15: BasicInputTest.ValidFile ....................................................   Passed    0.00 sec
        Start  83: TestTrueNorthModel.SetThresholdAndUpdateFires
 32/170 Test  #60: MemoryAwareCoreTest.FanInRejectsOneBitSmallerBudgetWithChargeDetails ........   Passed    0.00 sec
        Start 106: YamlArchTest.MissingCoreSectionThrows
 33/170 Test  #59: MemoryAwareCoreTest.FanInExactlyFillsBudgetWithExplicitWideSynapse ..........   Passed    0.00 sec
        Start 157: YamlSnnTest.ParseMappingInfo_AllHardwareUnits
 34/170 Test  #83: TestTrueNorthModel.SetThresholdAndUpdateFires ...............................   Passed    0.00 sec
        Start 121: YamlSnnTest.ParseNetworkSection_InvalidFormatThrows
 35/170 Test #106: YamlArchTest.MissingCoreSectionThrows .......................................   Passed    0.00 sec
        Start  87: TestTrueNorthModel.LeakTowardsZeroBothDirections
 36/170 Test #157: YamlSnnTest.ParseMappingInfo_AllHardwareUnits ...............................   Passed    0.00 sec
        Start  62: MemoryAwareCoreTest.ReloadResetsMemoryAccounting
 37/170 Test #121: YamlSnnTest.ParseNetworkSection_InvalidFormatThrows .........................   Passed    0.00 sec
        Start 102: YamlArchTest.ParsesBasicArchitecture
 38/170 Test  #87: TestTrueNorthModel.LeakTowardsZeroBothDirections ............................   Passed    0.00 sec
        Start 101: YamlArchTest.DescriptionParseTileMetricsYaml_Valid
 39/170 Test  #62: MemoryAwareCoreTest.ReloadResetsMemoryAccounting ............................   Passed    0.00 sec
        Start  37: LoihiLifModelTest.NoiseFileFailsToOpen
 40/170 Test #102: YamlArchTest.ParsesBasicArchitecture ........................................   Passed    0.00 sec
        Start  42: LoihiLifModelTest.GenerateNoiseFromFile
 41/170 Test #101: YamlArchTest.DescriptionParseTileMetricsYaml_Valid ..........................   Passed    0.00 sec
        Start  91: TestTrueNorthModel.RandomizedThresholdAffectsPotential
 42/170 Test  #37: LoihiLifModelTest.NoiseFileFailsToOpen ......................................   Passed    0.00 sec
        Start   7: TestAccumulatorModel.UnknownAttributeDoesNotThrow
 43/170 Test  #42: LoihiLifModelTest.GenerateNoiseFromFile .....................................   Passed    0.00 sec
        Start  57: MemoryAwareCoreTest.SingleNeuronLargerThanBudgetIsRejected
 44/170 Test  #91: TestTrueNorthModel.RandomizedThresholdAffectsPotential ......................   Passed    0.00 sec
        Start 164: YamlSnnTest.WriteNetwork_ExistingFileWithInvalidYAML
 45/170 Test   #7: TestAccumulatorModel.UnknownAttributeDoesNotThrow ...........................   Passed    0.00 sec
        Start   9: BasicInputTest.ParseValidInput
 46/170 Test  #57: MemoryAwareCoreTest.SingleNeuronLargerThanBudgetIsRejected ..................   Passed    0.00 sec
        Start  51: LoihiLifModelTest.NoiseEOFTriggersReset
 47/170 Test #164: YamlSnnTest.WriteNetwork_ExistingFileWithInvalidYAML ........................   Passed    0.00 sec
        Start 140: YamlSnnTest.ParseEdgeAttributes_UnitSpecific
 48/170 Test   #9: BasicInputTest.ParseValidInput ..............................................   Passed    0.00 sec
        Start 105: YamlArchTest.MissingTileSectionThrows
 49/170 Test  #51: LoihiLifModelTest.NoiseEOFTriggersReset .....................................   Passed    0.00 sec
        Start  50: LoihiLifModelTest.NoiseGeneratesSignBit
 50/170 Test #140: YamlSnnTest.ParseEdgeAttributes_UnitSpecific ................................   Passed    0.00 sec
        Start  85: TestTrueNorthModel.ResetClearsPotential
 51/170 Test #105: YamlArchTest.MissingTileSectionThrows .......................................   Passed    0.00 sec
        Start  56: MemoryAwareCoreTest.OverflowNamesCoreBudgetAndCharge
 52/170 Test  #50: LoihiLifModelTest.NoiseGeneratesSignBit .....................................   Passed    0.00 sec
        Start  58: MemoryAwareCoreTest.CountCapRejectsFirstNeuronPastBoundary
 53/170 Test  #85: TestTrueNorthModel.ResetClearsPotential .....................................   Passed    0.00 sec
        Start 136: YamlSnnTest.ParseNeuronConnection_InvalidTargetGroup
 54/170 Test  #56: MemoryAwareCoreTest.OverflowNamesCoreBudgetAndCharge ........................   Passed    0.00 sec
        Start  14: BasicInputTest.FileDoesNotExist
 55/170 Test  #58: MemoryAwareCoreTest.CountCapRejectsFirstNeuronPastBoundary ..................   Passed    0.00 sec
        Start  70: TestMultiTapModel1D.TimeConstantsResizing
 56/170 Test #136: YamlSnnTest.ParseNeuronConnection_InvalidTargetGroup ........................   Passed    0.00 sec
        Start 107: YamlArchTest.MissingSomaSectionThrows
 57/170 Test  #14: BasicInputTest.FileDoesNotExist .............................................   Passed    0.00 sec
        Start 122: YamlSnnTest.ParseMultipleNetworks
 58/170 Test  #70: TestMultiTapModel1D.TimeConstantsResizing ...................................   Passed    0.00 sec
        Start  45: LoihiLifModelTest.ThrowsWhenSkippingTimestep
 59/170 Test #107: YamlArchTest.MissingSomaSectionThrows .......................................   Passed    0.00 sec
        Start  49: LoihiLifModelTest.NoiseFileEmptyThrows
 60/170 Test #122: YamlSnnTest.ParseMultipleNetworks ...........................................   Passed    0.00 sec
        Start  90: TestTrueNorthModel.ReverseResetModes
 61/170 Test  #45: LoihiLifModelTest.ThrowsWhenSkippingTimestep ................................   Passed    0.00 sec
        Start  69: TestMultiTapModel1D.TapsResizeValid
 62/170 Test  #49: LoihiLifModelTest.NoiseFileEmptyThrows ......................................   Passed    0.00 sec
        Start 169: YamlSnnTest.Conv2D_WrongOutputNeuronCount
 63/170 Test  #90: TestTrueNorthModel.ReverseResetModes ........................................   Passed    0.00 sec
        Start  17: ConnectNeuronsSparseTest.MultipleEdgesFromSameSourceGetDistinctAttributes
 64/170 Test  #69: TestMultiTapModel1D.TapsResizeValid .........................................   Passed    0.00 sec
        Start  53: LoihiLifModelTest.SetForceSomaUpdate
 65/170 Test #169: YamlSnnTest.Conv2D_WrongOutputNeuronCount ...................................   Passed    0.00 sec
        Start  92: TestTrueNorthModel.RandomMaskNegativeThrows
 66/170 Test  #17: ConnectNeuronsSparseTest.MultipleEdgesFromSameSourceGetDistinctAttributes ...   Passed    0.00 sec
        Start 108: YamlArchTest.LoadArchFromFile_FileNotOpen
 67/170 Test  #53: LoihiLifModelTest.SetForceSomaUpdate ........................................   Passed    0.00 sec
        Start  48: LoihiLifModelTest.NoiseStreamEOFTriggersResetAndInvalidEntry
 68/170 Test  #92: TestTrueNorthModel.RandomMaskNegativeThrows .................................   Passed    0.00 sec
        Start  71: TestMultiTapModel1D.TimeConstantsResizeLargerVector
 69/170 Test #108: YamlArchTest.LoadArchFromFile_FileNotOpen ...................................   Passed    0.00 sec
        Start 118: YamlSnnTest.ParseNeuronSimAttributesListOfMapsInline
 70/170 Test  #48: LoihiLifModelTest.NoiseStreamEOFTriggersResetAndInvalidEntry ................   Passed    0.00 sec
        Start  52: LoihiLifModelTest.NoiseStreamNotOpenOnUpdateTriggersInfo
 71/170 Test  #71: TestMultiTapModel1D.TimeConstantsResizeLargerVector .........................   Passed    0.00 sec
        Start  99: YamlArchTest.RejectScaledEnergyWithoutLegacyTripletAtParseTime
 72/170 Test #118: YamlSnnTest.ParseNeuronSimAttributesListOfMapsInline ........................   Passed    0.00 sec
        Start  38: LoihiLifModelTest.SetReverseAttributesAndBias
 73/170 Test  #52: LoihiLifModelTest.NoiseStreamNotOpenOnUpdateTriggersInfo ....................   Passed    0.00 sec
        Start  33: ModelGetPipelineUnit.ReturnsCorrectModels
 74/170 Test  #99: YamlArchTest.RejectScaledEnergyWithoutLegacyTripletAtParseTime ..............   Passed    0.00 sec
        Start  98: YamlArchTest.ParseMemoryAwareCoreAttributes
 75/170 Test  #38: LoihiLifModelTest.SetReverseAttributesAndBias ...............................   Passed    0.00 sec
        Start 137: YamlSnnTest.ParseNeuronConnection_OutOfBoundsNeuronId
 76/170 Test  #33: ModelGetPipelineUnit.ReturnsCorrectModels ...................................   Passed    0.00 sec
        Start  89: TestTrueNorthModel.ThresholdAndResetModes
 77/170 Test  #98: YamlArchTest.ParseMemoryAwareCoreAttributes .................................   Passed    0.00 sec
        Start  84: TestTrueNorthModel.LeakReducesPotential
 78/170 Test #137: YamlSnnTest.ParseNeuronConnection_OutOfBoundsNeuronId .......................   Passed    0.00 sec
        Start  43: LoihiLifModelTest.NoiseFileNotOpenThrows
 79/170 Test  #89: TestTrueNorthModel.ThresholdAndResetModes ...................................   Passed    0.00 sec
        Start   8: InitialTest.CheckTestFunctionality
 80/170 Test  #84: TestTrueNorthModel.LeakReducesPotential .....................................   Passed    0.00 sec
        Start 170: YamlSnnTest.Conv2D_WrongInputNeuronCount
 81/170 Test  #43: LoihiLifModelTest.NoiseFileNotOpenThrows ....................................   Passed    0.00 sec
        Start  81: TestMultiTapModel1D.TimeConstantsTooFewThrows
 82/170 Test   #8: InitialTest.CheckTestFunctionality ..........................................   Passed    0.00 sec
        Start 117: YamlSnnTest.ParseNeuronSimAttributesMapFlow
 83/170 Test #170: YamlSnnTest.Conv2D_WrongInputNeuronCount ....................................   Passed    0.00 sec
        Start 138: YamlSnnTest.ParseHyperedge_NoTypeThrows
 84/170 Test  #81: TestMultiTapModel1D.TimeConstantsTooFewThrows ...............................   Passed    0.00 sec
        Start  86: TestTrueNorthModel.SetReverseAttributesAndBias
 85/170 Test #117: YamlSnnTest.ParseNeuronSimAttributesMapFlow .................................   Passed    0.00 sec
        Start  21: TestCurrentBasedSynapseModel.ResizesCorrectlyOnLargeIndex
 86/170 Test #138: YamlSnnTest.ParseHyperedge_NoTypeThrows .....................................   Passed    0.00 sec
        Start 149: YamlSnnTest.ParseSparseHyperedge_InvalidPairTypeThrows
 87/170 Test  #86: TestTrueNorthModel.SetReverseAttributesAndBias ..............................   Passed    0.00 sec
        Start 104: YamlArchTest.ParsesCoreRangeNotation
 88/170 Test  #21: TestCurrentBasedSynapseModel.ResizesCorrectlyOnLargeIndex ...................   Passed    0.00 sec
        Start 126: YamlSnnTest.ParseEdgeDescription_HyperedgeNoNeuronOffset
 89/170 Test #149: YamlSnnTest.ParseSparseHyperedge_InvalidPairTypeThrows ......................   Passed    0.00 sec
        Start  93: TestTrueNorthModel.RandomMaskEnablesRandomizedThreshold
 90/170 Test #104: YamlArchTest.ParsesCoreRangeNotation ........................................   Passed    0.00 sec
        Start 127: YamlSnnTest.ParseEdgeDescription_WithWhitespace
 91/170 Test #126: YamlSnnTest.ParseEdgeDescription_HyperedgeNoNeuronOffset ....................   Passed    0.00 sec
        Start 139: YamlSnnTest.ParseHyperedge_InvalidTypeThrows
 92/170 Test  #93: TestTrueNorthModel.RandomMaskEnablesRandomizedThreshold .....................   Passed    0.00 sec
        Start  35: LoihiLifModelTest.DoesNotFireBelowThreshold
 93/170 Test #127: YamlSnnTest.ParseEdgeDescription_WithWhitespace .............................   Passed    0.00 sec
        Start  24: TestInputModel.GeneratesSpikeWhenSpikeValueSet
 94/170 Test #139: YamlSnnTest.ParseHyperedge_InvalidTypeThrows ................................   Passed    0.00 sec
        Start  32: ModelParseResetMode.ReturnsCorrectModes
 95/170 Test  #35: LoihiLifModelTest.DoesNotFireBelowThreshold .................................   Passed    0.00 sec
        Start  88: TestTrueNorthModel.LeakWithoutTowardsZeroIncreasesPotential
 96/170 Test  #24: TestInputModel.GeneratesSpikeWhenSpikeValueSet ..............................   Passed    0.00 sec
        Start 134: YamlSnnTest.ParseNetworkSection_MissingEdgesThrows
 97/170 Test  #32: ModelParseResetMode.ReturnsCorrectModes .....................................   Passed    0.00 sec
        Start 144: YamlSnnTest.ParseHyperedgeType_FromSequence
 98/170 Test  #88: TestTrueNorthModel.LeakWithoutTowardsZeroIncreasesPotential .................   Passed    0.00 sec
        Start 146: YamlSnnTest.ParseDenseHyperedge_NonListAttributeThrows
 99/170 Test #134: YamlSnnTest.ParseNetworkSection_MissingEdgesThrows ..........................   Passed    0.00 sec
        Start  18: ConnectNeuronsSparseTest.LargeSourceIdSmallEdgeCountDoesNotOverrun
100/170 Test #144: YamlSnnTest.ParseHyperedgeType_FromSequence .................................   Passed    0.00 sec
        Start  73: TestMultiTapModel1D.SpaceConstantsResizeLargerVector
101/170 Test #146: YamlSnnTest.ParseDenseHyperedge_NonListAttributeThrows ......................   Passed    0.00 sec
        Start  13: BasicInputTest.InvalidTimestepZero
102/170 Test  #18: ConnectNeuronsSparseTest.LargeSourceIdSmallEdgeCountDoesNotOverrun ..........   Passed    0.00 sec
        Start 162: YamlSnnTest.ParseNeuronGroupSection_NotSequenceThrows
103/170 Test  #73: TestMultiTapModel1D.SpaceConstantsResizeLargerVector ........................   Passed    0.00 sec
        Start  46: LoihiLifModelTest.AddsInputCurrentWhenProvided
104/170 Test  #13: BasicInputTest.InvalidTimestepZero ..........................................   Passed    0.00 sec
        Start 160: YamlSnnTest.ParseEdgesSection_NotSequenceThrows
105/170 Test #162: YamlSnnTest.ParseNeuronGroupSection_NotSequenceThrows .......................   Passed    0.00 sec
        Start  44: LoihiLifModelTest.ThrowsWhenUpdatingTwiceSameTimeStep
106/170 Test  #46: LoihiLifModelTest.AddsInputCurrentWhenProvided ..............................   Passed    0.00 sec
        Start  39: LoihiLifModelTest.LeakAndQuantizeReducesPotential
107/170 Test #160: YamlSnnTest.ParseEdgesSection_NotSequenceThrows .............................   Passed    0.00 sec
        Start 147: YamlSnnTest.ParseSparseHyperedge_InvalidPairFormat
108/170 Test  #44: LoihiLifModelTest.ThrowsWhenUpdatingTwiceSameTimeStep .......................   Passed    0.00 sec
        Start  10: BasicInputTest.MissingArguments
109/170 Test  #39: LoihiLifModelTest.LeakAndQuantizeReducesPotential ...........................   Passed    0.00 sec
        Start 115: YamlSnnTest.CountNeurons_InvalidFormatThrows
110/170 Test #147: YamlSnnTest.ParseSparseHyperedge_InvalidPairFormat ..........................   Passed    0.00 sec
        Start 103: YamlArchTest.ParsesTileRangeNotation
111/170 Test  #10: BasicInputTest.MissingArguments .............................................   Passed    0.00 sec
        Start  74: TestMultiTapModel1D.UnknownAttributeDoesNotThrow
112/170 Test #115: YamlSnnTest.CountNeurons_InvalidFormatThrows ................................   Passed    0.00 sec
        Start  11: BasicInputTest.InvalidTimestepNonNumeric
113/170 Test #103: YamlArchTest.ParsesTileRangeNotation ........................................   Passed    0.00 sec
        Start 112: YamlSnnTest.ParseEdgeDescription_MissingDotThrows
114/170 Test  #74: TestMultiTapModel1D.UnknownAttributeDoesNotThrow ............................   Passed    0.00 sec
        Start 132: YamlSnnTest.ParseNeuronSection_InvalidNeuronId
115/170 Test  #11: BasicInputTest.InvalidTimestepNonNumeric ....................................   Passed    0.00 sec
        Start 145: YamlSnnTest.ParseConv2dHyperedge_AllParameters
116/170 Test #112: YamlSnnTest.ParseEdgeDescription_MissingDotThrows ...........................   Passed    0.00 sec
        Start  20: TestCurrentBasedSynapseModel.WriteReturnsZero
117/170 Test #132: YamlSnnTest.ParseNeuronSection_InvalidNeuronId ..............................   Passed    0.00 sec
        Start 125: YamlSnnTest.ParseEdgeDescription_NoArrowThrows
118/170 Test #145: YamlSnnTest.ParseConv2dHyperedge_AllParameters ..............................   Passed    0.00 sec
        Start 148: YamlSnnTest.ParseSparseHyperedge_NonListPairsThrows
119/170 Test  #20: TestCurrentBasedSynapseModel.WriteReturnsZero ...............................   Passed    0.00 sec
        Start  72: TestMultiTapModel1D.SpaceConstantsResizing
120/170 Test #125: YamlSnnTest.ParseEdgeDescription_NoArrowThrows ..............................   Passed    0.00 sec
        Start  25: TestInputModel.NoSpikeWhenSpikeValueZero
121/170 Test #148: YamlSnnTest.ParseSparseHyperedge_NonListPairsThrows .........................   Passed    0.00 sec
        Start 123: YamlSnnTest.WriteEdgeFormat
122/170 Test  #72: TestMultiTapModel1D.SpaceConstantsResizing ..................................   Passed    0.00 sec
        Start  29: TestInputModel.SetsRate
123/170 Test  #25: TestInputModel.NoSpikeWhenSpikeValueZero ....................................   Passed    0.00 sec
        Start 128: YamlSnnTest.CountNeurons_MapFormatThrows
124/170 Test #123: YamlSnnTest.WriteEdgeFormat .................................................   Passed    0.00 sec
        Start  97: YamlArchTest.ParseAxonOutAttributes_Invalid
125/170 Test  #29: TestInputModel.SetsRate .....................................................   Passed    0.00 sec
        Start  79: TestMultiTapModel1D.CalculateNextStateChangesVoltages
126/170 Test #128: YamlSnnTest.CountNeurons_MapFormatThrows ....................................   Passed    0.00 sec
        Start  95: YamlArchTest.ParseAxonInAttributes_Invalid
127/170 Test  #97: YamlArchTest.ParseAxonOutAttributes_Invalid .................................   Passed    0.00 sec
        Start 135: YamlSnnTest.ParseNeuronConnection_InvalidSourceGroup
128/170 Test  #79: TestMultiTapModel1D.CalculateNextStateChangesVoltages .......................   Passed    0.00 sec
        Start 161: YamlSnnTest.ParseNeuronSection_NotSequenceThrows
129/170 Test  #95: YamlArchTest.ParseAxonInAttributes_Invalid ..................................   Passed    0.00 sec
        Start 111: YamlSnnTest.ParseEdgeDescription_Valid
130/170 Test #135: YamlSnnTest.ParseNeuronConnection_InvalidSourceGroup ........................   Passed    0.00 sec
        Start 131: YamlSnnTest.ParseNeuronAttributes_UnitSpecificModelAttributes
131/170 Test #161: YamlSnnTest.ParseNeuronSection_NotSequenceThrows ............................   Passed    0.00 sec
        Start  75: TestMultiTapModel1D.InputCurrentAdds
132/170 Test #111: YamlSnnTest.ParseEdgeDescription_Valid ......................................   Passed    0.00 sec
        Start  77: TestMultiTapModel1D.InvalidTapThrows
133/170 Test #131: YamlSnnTest.ParseNeuronAttributes_UnitSpecificModelAttributes ...............   Passed    0.00 sec
        Start 100: YamlArchTest.ParseProcessingUnitAttributesWithPlugin
134/170 Test  #75: TestMultiTapModel1D.InputCurrentAdds ........................................   Passed    0.00 sec
        Start  12: BasicInputTest.InvalidTimestepNegative
135/170 Test  #77: TestMultiTapModel1D.InvalidTapThrows ........................................   Passed    0.00 sec
        Start 155: YamlSnnTest.ParseNeuronGroup_NoNeuronsSection
136/170 Test #100: YamlArchTest.ParseProcessingUnitAttributesWithPlugin ........................   Passed    0.00 sec
        Start  40: LoihiLifModelTest.FiresWithSoftReset
137/170 Test  #12: BasicInputTest.InvalidTimestepNegative ......................................   Passed    0.00 sec
        Start  23: TestCurrentBasedSynapseModel.TestReset
138/170 Test #155: YamlSnnTest.ParseNeuronGroup_NoNeuronsSection ...............................   Passed    0.00 sec
        Start  47: LoihiLifModelTest.ResetClearsState
139/170 Test  #40: LoihiLifModelTest.FiresWithSoftReset ........................................   Passed    0.00 sec
        Start 130: YamlSnnTest.ParseNeuronAttributes_HardwareUnits
140/170 Test  #23: TestCurrentBasedSynapseModel.TestReset ......................................   Passed    0.00 sec
        Start 120: YamlSnnTest.ParseFullNetworkSection
141/170 Test  #47: LoihiLifModelTest.ResetClearsState ..........................................   Passed    0.00 sec
        Start 119: YamlSnnTest.ParseNeuronSimAttributesMapInline
142/170 Test #130: YamlSnnTest.ParseNeuronAttributes_HardwareUnits .............................   Passed    0.00 sec
        Start  34: LoihiLifModelTest.FiresWhenAboveThreshold
143/170 Test #120: YamlSnnTest.ParseFullNetworkSection .........................................   Passed    0.00 sec
        Start  31: TestInputModel.GeneratesSpikeWithRate
144/170 Test #119: YamlSnnTest.ParseNeuronSimAttributesMapInline ...............................   Passed    0.00 sec
        Start  41: LoihiLifModelTest.ReverseThresholdBranches
145/170 Test  #34: LoihiLifModelTest.FiresWhenAboveThreshold ...................................   Passed    0.00 sec
        Start  19: TestCurrentBasedSynapseModel.ReadReturnsCorrectWeight
146/170 Test  #31: TestInputModel.GeneratesSpikeWithRate .......................................   Passed    0.00 sec
        Start  96: YamlArchTest.ParseAxonOutAttributes_Valid
147/170 Test  #41: LoihiLifModelTest.ReverseThresholdBranches ..................................   Passed    0.00 sec
        Start  82: TestMultiTapModel1D.SpaceConstantsTooFewThrows
148/170 Test  #19: TestCurrentBasedSynapseModel.ReadReturnsCorrectWeight .......................   Passed    0.00 sec
        Start  76: TestMultiTapModel1D.InputCurrentToMappedTap
149/170 Test  #96: YamlArchTest.ParseAxonOutAttributes_Valid ...................................   Passed    0.00 sec
        Start 114: YamlSnnTest.CountNeurons_WithRangesAndSingles
150/170 Test  #82: TestMultiTapModel1D.SpaceConstantsTooFewThrows ..............................   Passed    0.00 sec
        Start  36: LoihiLifModelTest.StableWithoutInput
151/170 Test  #76: TestMultiTapModel1D.InputCurrentToMappedTap .................................   Passed    0.00 sec
        Start  94: YamlArchTest.ParseAxonInAttributes_Valid
152/170 Test #114: YamlSnnTest.CountNeurons_WithRangesAndSingles ...............................   Passed    0.00 sec
        Start 116: YamlSnnTest.ParseNeuronSimAttributesListOfMapsFlow
153/170 Test  #36: LoihiLifModelTest.StableWithoutInput ........................................   Passed    0.00 sec
        Start 133: YamlSnnTest.ParseNetworkSection_MissingGroupsThrows
154/170 Test  #94: YamlArchTest.ParseAxonInAttributes_Valid ....................................   Passed    0.00 sec
        Start  26: TestInputModel.ResetClearsState
155/170 Test #116: YamlSnnTest.ParseNeuronSimAttributesListOfMapsFlow ..........................   Passed    0.00 sec
        Start 156: YamlSnnTest.ParseNeuronGroup_EmptyName
156/170 Test #133: YamlSnnTest.ParseNetworkSection_MissingGroupsThrows .........................   Passed    0.00 sec
        Start  28: TestInputModel.SetsPoissonProbability
157/170 Test  #26: TestInputModel.ResetClearsState .............................................   Passed    0.00 sec
        Start  27: TestInputModel.ExternalCurrentThrows
158/170 Test #156: YamlSnnTest.ParseNeuronGroup_EmptyName ......................................   Passed    0.00 sec
        Start  22: TestCurrentBasedSynapseModel.MultipleWeightsMaintainValues
159/170 Test  #28: TestInputModel.SetsPoissonProbability .......................................   Passed    0.00 sec
        Start  16: ConnectNeuronsSparseTest.AttributesIndexedByEdgePositionNotSourceId
160/170 Test  #27: TestInputModel.ExternalCurrentThrows ........................................   Passed    0.00 sec
        Start 129: YamlSnnTest.CountNeurons_NestedMapInList
161/170 Test  #22: TestCurrentBasedSynapseModel.MultipleWeightsMaintainValues ..................   Passed    0.00 sec
        Start 113: YamlSnnTest.ParseEdgeDescription_ExtremeWhitespace
162/170 Test  #16: ConnectNeuronsSparseTest.AttributesIndexedByEdgePositionNotSourceId .........   Passed    0.00 sec
        Start  78: TestMultiTapModel1D.ResetClearsVoltages
163/170 Test #129: YamlSnnTest.CountNeurons_NestedMapInList ....................................   Passed    0.00 sec
        Start  80: TestMultiTapModel1D.ReduceNumberOfTapsTriggersWarningPath
164/170 Test #113: YamlSnnTest.ParseEdgeDescription_ExtremeWhitespace ..........................   Passed    0.00 sec
        Start  30: TestInputModel.GeneratesSpikeWithPoisson
165/170 Test  #78: TestMultiTapModel1D.ResetClearsVoltages .....................................   Passed    0.00 sec
166/170 Test  #80: TestMultiTapModel1D.ReduceNumberOfTapsTriggersWarningPath ...................   Passed    0.00 sec
167/170 Test  #30: TestInputModel.GeneratesSpikeWithPoisson ....................................   Passed    0.00 sec
168/170 Test   #3: icons_combined_memory_smoke .................................................   Passed    0.12 sec
169/170 Test   #2: lif_autorange ...............................................................   Passed    2.19 sec
170/170 Test   #4: icons_gatefix_fixed_mode ....................................................   Passed    2.20 sec

100% tests passed, 0 tests failed out of 170

Label Time Summary:
ci       =   2.66 sec*proc (169 tests)
dev      =   4.86 sec*proc (170 tests)
icons    =   2.32 sec*proc (2 tests)
unit     =   2.53 sec*proc (168 tests)

Total Test time (real) =   2.21 sec
exit=0 wall_seconds=2.305
```
