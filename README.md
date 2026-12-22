# NeuroStride — Walker Lab

An interactive neural-network playground where a population of tiny walkers evolves a better gait. Each walker's 5–8–2 feed-forward brain reads gait phase, body tilt, angular velocity, and speed, then controls its two legs. A genetic algorithm selects walkers that travel farther while staying upright and mutates their network weights for the next generation.

The animation uses a deliberately small 2D physics model so training runs instantly in the browser; it is an educational demo, not a physical robotics simulator. Champion notes are saved by the Flask backend in `mini_ai_lab/data/experiments.json`.

## Run locally

```bash
python -m pip install Flask
python mini_ai_lab/app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), then start evolving or train one generation at a time. Save a champion to keep its generation and fitness in the lab notes.
