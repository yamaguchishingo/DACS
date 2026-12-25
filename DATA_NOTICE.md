# Data notice

| Path | What it is | License |
|---|---|---|
| `iotlab_dacs_evaluation.ipynb` | Code | MIT (see `LICENSE`) |
| `results/full/*.csv`, `figures/` | Results computed for the paper | CC BY 4.0 |
| `results/iotlab_nodes.json` | Snapshot of the public FIT IoT-LAB node list (positions and states), retrieved 2026-12-14 from `https://www.iot-lab.info/api/nodes`; SHA-256 `756bab65df1acadd1406f8df01e06871fc65f12c7536b36e12003cc96c5b97cf` | Not mine to license (see below) |

`results/iotlab_nodes.json` is an unmodified copy of data published by
FIT IoT-LAB. It is included because the live data change over time
(node states in particular), and without a fixed snapshot the results
in the paper cannot be reproduced. The testbed's terms of use do not
state a license for this data. I claim no rights over it; rights
remain with the FIT IoT-LAB operators. If you hold rights in this data
and want it removed, please open an issue or contact me.

The file contains no user accounts or experiment data.

`results/full/table_*.csv` are the aggregated tables as printed in
the paper, included alongside the per-source rows so the printed
numbers can be checked directly.

## Acknowledgement

This work uses FIT IoT-LAB (https://www.iot-lab.info). Please cite:

C. Adjih et al., "FIT IoT-LAB: A large scale open experimental IoT testbed,"
IEEE 2nd World Forum on Internet of Things (WF-IoT), 2015.
