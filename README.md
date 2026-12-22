# NeuroStride — Walker Lab

An interactive neural-network playground where a population of tiny walkers evolves a better gait. Each walker's 18–16–4 feed-forward brain reads body pitch and speed, pelvis position, hip/knee angles and velocities, gait phase, and foot contact. Its four outputs apply torque at the left/right hip and knee joints. A genetic algorithm selects walkers that travel farther and stay upright, then mutates their network weights for the next generation.

The browser runs a lightweight articulated 2D model with gravity, joint inertia, foot-ground contact, friction, and torso collision. A walker falls when its body contacts the ground, not from an arbitrary pitch-angle cutoff. This is an educational simulation rather than a full robotics physics engine. Champion notes are saved by the Flask backend in `mini_ai_lab/data/experiments.json`.

## Run locally

```bash
python -m pip install Flask
python mini_ai_lab/app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), then start evolving or train one generation at a time. Save a champion to keep its generation and fitness in the lab notes.
