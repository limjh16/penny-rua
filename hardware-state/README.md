# Captured hardware tuning

This directory preserves the external hardware assets used by the working physical stroke. These are saved copies. The current launch scripts still read the original parent-level folders.

## Contents

- board-config/so101/profiles contains the board controller configuration, including the disabled floor guard.
- board-config/so101/board-model contains the robot meshes, URDF, MJCF and assembly manifest. The upper pan limit is 125.12 degrees.
- so101-setup/arms/5B90101464 contains the arm registration, alignment, calibration and calibration backups.
- calibration-mirror contains the matching LeRobot calibration copy used by RUA.
- loaded-controller-settings.json records the active controller limits and protections without runtime credentials.
- dev and start-board preserve the parent-level environment and launcher.
- SHA256SUMS.json verifies the copied file contents.

## Working motion parameters

The executed primitive remains ../stream_push.py with its helpers and ../contact_pose.json. Its planting target is approximately Z = -149.26 mm in the arm frame, with the shoulder pan changed to 80 degrees for planting. The sweep ends at 124.12 degrees, one degree inside the measured 125.12-degree endpoint.

The fingers are closed and tilted approximately 9.7 degrees inward. Planting follows a vertical Cartesian line. The return hover retains the 20 mm clearance increase. All phases use the 2.5 rad/s speed cap, approximately 143.2 degrees per second, with acceleration and jerk bounds of 5 rad/s² and 80 rad/s³. Physical force is not measured.

## Hardware register and coordinate preservation

Motor 1 max_position_limit changed from 3284 to 3546 encoder counts. Homing offset, alignment offsets, joint direction, other motor ranges and other sampled protections were preserved. The register readbacks and update utility are saved in the repository parent beside this directory.

The calibrated pan range is approximately -115.26 to 125.12 degrees. The kinematic model lower bound remains -110 degrees. This snapshot changed only the upper model endpoint.

The two calibration files, the updated URDF and the runtime upper limit were compared and agree. Updating a file alone does not update motor EEPROM. A different arm must use its own calibration. A replacement computer attached to this same arm must retain matching calibration and motor registers.

## Restoring on another computer

Keep rua and penny-rua as siblings. To reproduce the current parent-level layout, copy board-config, so101-setup, dev and start-board from this directory into their shared parent. Restore the calibration mirror into the project-local HF_HOME location configured by dev. Keep the model and profile paths relative as saved.

Rebuild the runtime for the target machine. The environment wrapper currently contains Mac-specific compiler paths, so it needs adapting for Linux. Installed environments, toolchains, camera setup and onboard deployment automation are not included here.

The repository is not yet a turnkey two-folder deployment. These files preserve the necessary tuning so the remaining packaging work does not require retuning the arm.

## Operating state

The floor guard is disabled. The physical stroke has no calibrated force feedback. RUA still applies its other configured tracking, joint, load and watchdog protections. Physical runs require supervision and an accessible kill switch.

This capture does not change the active arm configuration or send motor commands.
