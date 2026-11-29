# Xclipse 940 ISA experiment v1 (not a production driver)

This branch starts from main 74bc4665576ed195d64c4e45c50709f5ae4a100b. It does not advertise additional extensions or replace the system driver.

Use only with the matching Xclipse GPU Lab branch `codex/radv-isa-probe-v1`. In the standalone HAL process:
- unset/0: no compiler override.
- RADV_XCLIPSE_ISA_PROBE=dot4: preserve packed integer DOT including mixed signedness in compute NIR. Actual ACO GFX11 native DOT4 selection and clamp fields remain unchanged.
- RADV_XCLIPSE_ISA_PROBE=dot8: **deliberately changes shader semantics** by selecting GFX11 DOT8 instead of DOT4 for the dedicated test. Only matching probes expecting eight nibbles may be run with this setting; never use in applications, games, or a system Vulkan driver. Does not expose an INT4 API or establish general support.

Options are keyed to AC_XCLIPSE_940, ACO and GFX11 ISA, and separate cache-key bits distinguish modes. The probe disables disk shader cache, uses one invocation group, runs each shader/wave in a separate process, exports 64 results and final emitted DOT words (X940_ISA_WORD). ACO byte output is not independent disassembly. An opcode may be rejected, miscompute, or cause a GPU reset; failure is not proof of hardware absence. Stop on device loss, a timeout, or unexpected results. No automatic retries. Keep the stock driver intact. Future HP/DOT2/BF16/WMMA experiments are deliberately not enabled here.

Build:
```sh
BUILD_DIR=build-isa-v1 ./build.sh "$ANDROID_NDK_HOME"
```

See the matching Lab branch for the standalone WSL/ADB commands. Neither build nor device results have been validated when this branch is created.
