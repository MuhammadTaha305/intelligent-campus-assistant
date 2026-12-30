# Intelligent Campus Assistant

A desktop app that helps run a fictional university campus. It finds walking routes, repairs the class timetable when a room is lost, estimates how crowded things are from unreliable sensors, and recommends what to do next. Each recommendation comes with the evidence behind it.

It combines four AI techniques, each of which feeds the others:

- **Navigation:** BFS, DFS, UCS and A* over 41 locations and 177 directed links, with closures, congestion, restricted areas and step-free routes.
- **Scheduling:** a constraint solver (backtracking, MRV, LCV, forward checking, AC-3/MAC) for a 39-session timetable. Back-to-back classes must be within walking distance, using times from the navigation engine.
- **Uncertainty:** a 12-variable Bayesian network and a four-state hidden Markov model estimate occupancy, congestion and whether a sensor can be trusted.
- **Decisions:** a Markov decision process, solved with value iteration, picks an action based on both the risk and how reliable the evidence is.

The search, constraint-solving and inference algorithms are implemented directly in Python, without AI or solver libraries. No internet connection or API key is needed.

![Navigation tab showing a route replanned around a flooded path](docs/gui-navigation.png)

**[Watch the demo video](https://drive.google.com/file/d/10UKz3UtA02Y8okY4WIgr0pLQZh_G45Ku/view?usp=sharing)** · **[Read the project report (PDF)](docs/project-report.pdf)**

## Getting started

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python run_demo.py    # three scenarios in the terminal
python run_gui.py     # desktop app
```

The GUI uses `tkinter`, which some Linux distributions package separately (`sudo apt install python3-tk` on Debian/Ubuntu).

You can also query it from the command line:

```bash
python run_cli.py navigate "Main Gate" "Innovation Hub" --profile accessible
python run_cli.py reason Mon P2 --rain --reading
```

## Demo scenarios

1. **Route planning in a storm.** Rain, a busy period and a flooded path raise the estimated chance of congestion to 95.4%. A* replans the walk from Main Gate to Innovation Hub, which goes from 7.53 to 13.67 minutes.
2. **Losing a lecture hall.** Lecture Hall A closes for one period. The solver moves the one affected class to the Auditorium and leaves the other 38 sessions alone.
3. **A sensor that can't be trusted.** A faulty sensor reports a crowd while other observations look quiet. The assistant recommends checking the sensor instead of disrupting classes.

## The GUI

- **Dashboard:** overview and a glossary of the acronyms.
- **Navigation & Route Planning:** choose the algorithm and user profile, close locations or links, add congestion, and see the route on the map.
- **Resources & Scheduling:** close rooms, change capacities, switch solver settings and constraints, and see what the repair changed.
- **Trust, Uncertainty & Decisions:** set the evidence, sensor quality and reward profile, then inspect the probabilities and the chosen policy.
- **Integrated Viva Demo:** runs all three scenarios in one click.

## A bug worth mentioning

The first version of A* used straight-line distance as its heuristic. That turned out not to be admissible: the map coordinates are schematic, and some links are shorter than the straight line between their endpoints. The heuristic is now scaled by the smallest ratio of link length to straight-line distance (about 0.694). The tests check that it is consistent on every link a student can use, for every destination, and that A* matches the optimal UCS cost on all four benchmark routes.

## Tests and evaluation

```bash
pytest
python run_evaluation.py       # writes CSV/JSON to results/
python run_visualization.py    # writes charts to figures/ (run the evaluation first)
```

## Project structure

```text
├── run_gui.py               # desktop app
├── run_demo.py              # the three scenarios in the terminal
├── run_cli.py               # command-line queries
├── run_evaluation.py        # experiments
├── run_visualization.py     # charts
├── src/
│   ├── campus_ai/           # navigation
│   ├── campus_scheduler/    # timetable constraint solver
│   ├── trust_aware_campus/  # Bayesian network, HMM and MDP
│   └── integrated_ica/      # connects the engines; GUI and CLI
├── data/                    # timetable, walking-time cache, campus details
├── docs/                    # project report and screenshot
└── tests/
```

## Limitations

The campus is invented, and the probabilities and rewards were set by hand because there was no real sensor data to learn from. Timetable repair prefers small changes but doesn't guarantee the smallest possible one.

## Authors

Hisham Mahmood and Muhammad Taha. Built for CS-370 Artificial Intelligence, summer 2026.
