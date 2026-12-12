# State-of-charge estimation: Coulomb counting against an extended Kalman filter

Compares two ways a battery management system can estimate state of charge (SoC):
- **Coulomb counting:** integrates the measured current. It inherits any error in the starting SoC and drifts with current-sensor offset.
- **Extended Kalman filter (EKF):** propagates a cell model (open-circuit voltage, R0 and one RC pair) and corrects the estimate with the measured terminal voltage.

## Result of the demo (5 Ah cell, 3 h variable discharge, start guess 80 % against true 95 %, 50 mA sensor offset)

| Method | Final SoC error |
|---|---|
| Coulomb counting | 18.00 % |
| EKF | 1.16 % (RMS 0.43 % after the first 10 min) |

![SoC estimation](figures/soc_estimation.png)

## Run
```
pip install -r requirements.txt
python soc_ekf.py
```
The cell parameters and OCV table are illustrative (NMC-like). An LFP cell, with its flat voltage plateau, gives the EKF much less information in the mid-SoC range; try it by replacing `OCV_PTS`.
