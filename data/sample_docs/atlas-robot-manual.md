# Atlas-7 Warehouse Robot Manual

## Specifications

The Atlas-7 lifts loads of up to 35 kg and moves at up to 1.8 metres per second. It weighs 142 kg. The operating temperature range is 0 to 40 degrees Celsius.

## Battery and Charging

A full charge takes 90 minutes and lasts for about 11 hours of normal operation. The robot returns to its dock on its own when the charge falls below 15 percent. Replace the battery pack after 1,200 full charge cycles.

## Error Codes

### ERR-4012

The gripper motor has overheated. Stop the current task and let the arm cool for 20 minutes. If the code returns within a day, replace the gripper fan, part number LR-GF-221.

### ERR-4021

The gripper has lost calibration. Run `atlas calibrate --gripper` with no load attached. Calibration takes about 3 minutes.

### ERR-5003

The lidar sensor is blocked or dirty. Clean the lens with a dry microfibre cloth. Never use alcohol, because it damages the coating.

### ERR-7100

The emergency stop circuit is open. Check that every emergency stop button is released, then restart the robot from the control panel. Do not bypass the circuit.

## Maintenance

Inspect the wheels every 250 operating hours. Lubricate the arm joints every 500 operating hours with LR-Lube 5. Only certified technicians may open the main housing.
