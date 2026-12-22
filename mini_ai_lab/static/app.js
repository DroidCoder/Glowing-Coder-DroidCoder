const INPUTS = 5;
const HIDDEN = 8;
const OUTPUTS = 2;
const POPULATION_SIZE = 32;
const EPISODE_SECONDS = 7;
const STEP = 1 / 60;
const EPISODE_STEPS = Math.round(EPISODE_SECONDS / STEP);

const state = {
  population: [],
  generation: 0,
  champion: null,
  championGeneration: 0,
  bestFitness: -Infinity,
  history: [],
  animation: null,
  running: false,
  evolving: false,
  timer: null,
  falls: 0,
  lastOutputs: [0, 0],
};

const walkerCanvas = document.getElementById("walker-canvas");
const brainCanvas = document.getElementById("brain-canvas");
const fitnessCanvas = document.getElementById("fitness-canvas");
const message = document.getElementById("message");

function randomWeight(scale = 1) {
  return (Math.random() * 2 - 1) * scale;
}

function makeGenome() {
  return {
    inputWeights: Array.from({ length: INPUTS * HIDDEN }, () => randomWeight(1.2)),
    hiddenBiases: Array.from({ length: HIDDEN }, () => randomWeight(0.5)),
    outputWeights: Array.from({ length: HIDDEN * OUTPUTS }, () => randomWeight(1.2)),
    outputBiases: Array.from({ length: OUTPUTS }, () => randomWeight(0.5)),
  };
}

function makeGaitGenome() {
  const genome = {
    inputWeights: Array(INPUTS * HIDDEN).fill(0),
    hiddenBiases: Array(HIDDEN).fill(0),
    outputWeights: Array(HIDDEN * OUTPUTS).fill(0),
    outputBiases: Array(OUTPUTS).fill(0),
  };
  genome.inputWeights[0] = 2;
  genome.outputWeights[0] = 2.5;
  genome.outputWeights[1] = -2.5;
  return genome;
}

function makeInitialPopulation() {
  const population = [makeGaitGenome()];
  while (population.length < 8) population.push(mutate(makeGaitGenome(), 0.3));
  while (population.length < POPULATION_SIZE) population.push(makeGenome());
  return population;
}

function cloneGenome(genome) {
  return {
    inputWeights: [...genome.inputWeights],
    hiddenBiases: [...genome.hiddenBiases],
    outputWeights: [...genome.outputWeights],
    outputBiases: [...genome.outputBiases],
  };
}

function gaussian() {
  const first = Math.max(Math.random(), 1e-8);
  return Math.sqrt(-2 * Math.log(first)) * Math.cos(2 * Math.PI * Math.random());
}

function mutate(genome, amount = 0.24) {
  const child = cloneGenome(genome);
  for (const layer of [child.inputWeights, child.hiddenBiases, child.outputWeights, child.outputBiases]) {
    for (let i = 0; i < layer.length; i += 1) {
      if (Math.random() < 0.78) layer[i] = Math.max(-4, Math.min(4, layer[i] + gaussian() * amount));
    }
  }
  return child;
}

function crossover(first, second) {
  const child = cloneGenome(first);
  for (const key of ["inputWeights", "hiddenBiases", "outputWeights", "outputBiases"]) {
    for (let i = 0; i < child[key].length; i += 1) {
      if (Math.random() < 0.5) child[key][i] = second[key][i];
    }
  }
  return child;
}

function forward(genome, inputs) {
  const hidden = Array(HIDDEN);
  for (let h = 0; h < HIDDEN; h += 1) {
    let sum = genome.hiddenBiases[h];
    for (let i = 0; i < INPUTS; i += 1) sum += inputs[i] * genome.inputWeights[i * HIDDEN + h];
    hidden[h] = Math.tanh(sum);
  }
  const outputs = Array(OUTPUTS);
  for (let o = 0; o < OUTPUTS; o += 1) {
    let sum = genome.outputBiases[o];
    for (let h = 0; h < HIDDEN; h += 1) sum += hidden[h] * genome.outputWeights[h * OUTPUTS + o];
    outputs[o] = Math.tanh(sum);
  }
  return { hidden, outputs };
}

function makeWalker() {
  return {
    phase: 0,
    bodyAngle: 0.015,
    angularVelocity: 0,
    speed: 0,
    topSpeed: 0,
    distance: 0,
    time: 0,
    leanCost: 0,
    leftLeg: 0,
    rightLeg: 0,
    alive: true,
  };
}

function getSensors(walker) {
  return [
    Math.sin(walker.phase),
    Math.cos(walker.phase),
    Math.max(-1, Math.min(1, walker.bodyAngle / 0.8)),
    Math.max(-1, Math.min(1, walker.angularVelocity / 3)),
    Math.max(-1, Math.min(1, walker.speed / 3)),
  ];
}

function stepWalker(genome, walker, dt) {
  if (!walker.alive) return [0, 0];
  const { outputs } = forward(genome, getSensors(walker));
  const leftTarget = outputs[0] * 0.9;
  const rightTarget = outputs[1] * 0.9;
  const blend = Math.min(1, dt * 13);
  walker.leftLeg += (leftTarget - walker.leftLeg) * blend;
  walker.rightLeg += (rightTarget - walker.rightLeg) * blend;

  const stance = Math.max(0, Math.sin(walker.phase));
  const push = stance * Math.max(0, Math.sin(walker.leftLeg) - Math.sin(walker.rightLeg));
  walker.speed += (push * 2.8 - walker.speed * 0.85) * dt;
  walker.speed = Math.max(0, Math.min(3.2, walker.speed));
  walker.topSpeed = Math.max(walker.topSpeed, walker.speed);
  walker.distance += walker.speed * dt;

  const legTorque = (walker.leftLeg + walker.rightLeg) * 0.42;
  walker.angularVelocity += (legTorque - walker.bodyAngle * 1.8 - walker.angularVelocity * 1.15) * dt;
  walker.bodyAngle += walker.angularVelocity * dt;
  walker.phase += dt * 2 * Math.PI * 1.15;
  walker.time += dt;
  walker.leanCost += Math.abs(walker.bodyAngle) * dt;

  if (Math.abs(walker.bodyAngle) > 1.12) walker.alive = false;
  return outputs;
}

function evaluate(genome) {
  const walker = makeWalker();
  for (let step = 0; step < EPISODE_STEPS && walker.alive; step += 1) {
    stepWalker(genome, walker, STEP);
  }
  const fitness = walker.distance * 3 + walker.time * 0.3 - walker.leanCost * 0.8;
  return { genome, fitness, distance: walker.distance, time: walker.time, topSpeed: walker.topSpeed };
}

function breed(ranked) {
  const survivors = ranked.slice(0, Math.ceil(POPULATION_SIZE * 0.35));
  const next = [cloneGenome(ranked[0].genome), cloneGenome(ranked[1].genome)];
  while (next.length < POPULATION_SIZE) {
    const first = survivors[Math.floor(Math.random() * survivors.length)].genome;
    const second = survivors[Math.floor(Math.random() * survivors.length)].genome;
    next.push(mutate(crossover(first, second), 0.2));
  }
  return next;
}

function evolveOneGeneration() {
  if (state.evolving) return;
  state.evolving = true;
  document.getElementById("evolve-button").disabled = true;
  message.textContent = "Testing 32 brains against the walking course...";

  window.setTimeout(() => {
    const ranked = state.population.map(evaluate).sort((a, b) => b.fitness - a.fitness);
    state.generation += 1;
    const winner = ranked[0];
    state.history.push(winner.fitness);
    if (winner.fitness > state.bestFitness || !state.champion) {
      state.bestFitness = winner.fitness;
      state.champion = cloneGenome(winner.genome);
      state.championGeneration = state.generation;
      state.animation = makeWalker();
      document.getElementById("save-button").disabled = false;
    }
    state.population = breed(ranked);
    state.falls += ranked.filter((candidate) => candidate.time < EPISODE_SECONDS).length;
    updateStats(winner);
    drawFitness();
    state.evolving = false;
    document.getElementById("evolve-button").disabled = false;
    if (!state.running) message.textContent = `Generation ${state.generation} complete. Best walker traveled ${winner.distance.toFixed(2)} m.`;
  }, 20);
}

function updateStats(winner) {
  document.getElementById("generation").textContent = String(state.generation).padStart(2, "0");
  document.getElementById("champ-generation").textContent = `GEN ${state.championGeneration}`;
  document.getElementById("best-fitness").textContent = state.bestFitness.toFixed(1);
  document.getElementById("top-speed").innerHTML = `${winner.topSpeed.toFixed(2)} <small>m/s</small>`;
  document.getElementById("falls").textContent = state.falls.toLocaleString();
  document.getElementById("chart-latest").textContent = `GEN ${state.generation}`;
}

function fitCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.floor(rect.width * scale));
  const height = Math.max(1, Math.floor(rect.height * scale));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.setTransform(scale, 0, 0, scale, 0, 0);
  return { context, width: rect.width, height: rect.height };
}

function drawWalker() {
  const { context: ctx, width, height } = fitCanvas(walkerCanvas);
  if (!width || !height) return;
  const sky = ctx.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, "#151a26");
  sky.addColorStop(1, "#11151e");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, width, height);

  const horizon = height * 0.78;
  const distance = state.animation?.distance || 0;
  const gridOffset = (distance * 24) % 54;
  ctx.strokeStyle = "rgba(134, 153, 183, 0.09)";
  ctx.lineWidth = 1;
  for (let x = -54; x < width + 54; x += 54) {
    ctx.beginPath();
    ctx.moveTo(x - gridOffset, horizon);
    ctx.lineTo(x - gridOffset - 65, height);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(0, horizon);
  ctx.lineTo(width, horizon);
  ctx.strokeStyle = "rgba(134, 153, 183, 0.22)";
  ctx.stroke();

  const walker = state.animation || makeWalker();
  const x = width * 0.48;
  const pelvisY = horizon - 71 + Math.sin(walker.phase * 2) * 2.2;
  const torsoAngle = walker.alive ? walker.bodyAngle : Math.sign(walker.bodyAngle || 1) * 0.9;
  const scale = Math.min(1, height / 270);

  ctx.save();
  ctx.translate(x, pelvisY);
  ctx.scale(scale, scale);
  ctx.rotate(torsoAngle);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#75e3bd";
  ctx.lineWidth = 8;
  ctx.beginPath();
  ctx.moveTo(0, 1);
  ctx.lineTo(0, -55);
  ctx.stroke();
  ctx.fillStyle = "#f4f3e8";
  ctx.beginPath();
  ctx.arc(0, -72, 14, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#151a26";
  ctx.beginPath();
  ctx.arc(5, -74, 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#75e3bd";
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(0, -48);
  ctx.lineTo(-18, -21);
  ctx.lineTo(-23 + Math.sin(walker.phase) * 4, -10);
  ctx.moveTo(0, -48);
  ctx.lineTo(18, -21);
  ctx.lineTo(23 + Math.sin(walker.phase + Math.PI) * 4, -10);
  ctx.stroke();
  ctx.restore();

  const legs = [
    { angle: walker.leftLeg + torsoAngle * 0.35, color: "#b9a2ff" },
    { angle: walker.rightLeg + torsoAngle * 0.35, color: "#75e3bd" },
  ];
  for (let index = 0; index < legs.length; index += 1) {
    const leg = legs[index];
    const hipX = x + (index === 0 ? -7 : 7);
    const hipY = pelvisY + 2;
    const footX = hipX + Math.sin(leg.angle) * 48;
    const footY = Math.min(horizon - 4, hipY + Math.cos(leg.angle) * 66);
    ctx.strokeStyle = leg.color;
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(hipX, hipY);
    ctx.lineTo(footX, footY - 5);
    ctx.stroke();
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(footX, footY - 5);
    ctx.lineTo(footX + 13, footY - 2);
    ctx.stroke();
  }

  ctx.fillStyle = "#8993aa";
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillText("2D PHYSICS MODEL", 16, height - 14);
  const fillWidth = Math.max(0, Math.min(width - 32, distance * 10));
  ctx.fillStyle = "rgba(117, 227, 189, 0.12)";
  ctx.fillRect(16, 16, width - 32, 3);
  ctx.fillStyle = "#75e3bd";
  ctx.fillRect(16, 16, fillWidth, 3);
}

function drawBrain() {
  const { context: ctx, width, height } = fitCanvas(brainCanvas);
  if (!width || !height) return;
  ctx.clearRect(0, 0, width, height);
  const inputs = state.animation ? getSensors(state.animation) : [0, 1, 0, 0, 0];
  const genome = state.champion || makeGaitGenome();
  const { hidden, outputs } = forward(genome, inputs);
  const layers = [
    { count: INPUTS, x: width * 0.12, values: inputs, color: "#75e3bd" },
    { count: HIDDEN, x: width * 0.51, values: hidden, color: "#b9a2ff" },
    { count: OUTPUTS, x: width * 0.88, values: outputs, color: "#ffc978" },
  ];
  const nodeY = (layer, index) => height * 0.5 + (index - (layer.count - 1) / 2) * Math.min(17, height / 10);
  const pointX = (layer) => layer.x;
  const inputLayer = layers[0];
  const hiddenLayer = layers[1];
  const outputLayer = layers[2];

  ctx.lineWidth = 0.7;
  for (let i = 0; i < INPUTS; i += 1) {
    for (let h = 0; h < HIDDEN; h += 1) {
      const weight = genome.inputWeights[i * HIDDEN + h];
      ctx.strokeStyle = weight * inputs[i] >= 0 ? `rgba(117,227,189,${0.08 + Math.abs(weight * inputs[i]) * 0.16})` : `rgba(255,116,132,${0.08 + Math.abs(weight * inputs[i]) * 0.16})`;
      ctx.beginPath();
      ctx.moveTo(pointX(inputLayer), nodeY(inputLayer, i));
      ctx.lineTo(pointX(hiddenLayer), nodeY(hiddenLayer, h));
      ctx.stroke();
    }
  }
  for (let h = 0; h < HIDDEN; h += 1) {
    for (let o = 0; o < OUTPUTS; o += 1) {
      const weight = genome.outputWeights[h * OUTPUTS + o];
      ctx.strokeStyle = weight * hidden[h] >= 0 ? `rgba(185,162,255,${0.1 + Math.abs(weight * hidden[h]) * 0.16})` : `rgba(255,116,132,${0.1 + Math.abs(weight * hidden[h]) * 0.16})`;
      ctx.beginPath();
      ctx.moveTo(pointX(hiddenLayer), nodeY(hiddenLayer, h));
      ctx.lineTo(pointX(outputLayer), nodeY(outputLayer, o));
      ctx.stroke();
    }
  }

  for (const layer of layers) {
    for (let i = 0; i < layer.count; i += 1) {
      const y = nodeY(layer, i);
      ctx.beginPath();
      ctx.arc(layer.x, y, layer.count === HIDDEN ? 4.2 : 5, 0, Math.PI * 2);
      ctx.fillStyle = layer.color;
      ctx.globalAlpha = 0.35 + Math.abs(layer.values[i]) * 0.65;
      ctx.fill();
      ctx.globalAlpha = 1;
    }
  }
  state.lastOutputs = outputs;
  updateBrainOutputs(outputs);
}

function updateBrainOutputs(outputs) {
  for (let i = 0; i < 2; i += 1) {
    const value = outputs[i];
    const side = i === 0 ? "left" : "right";
    document.getElementById(`${side}-value`).textContent = value.toFixed(2);
    const bar = document.getElementById(`${side}-output`);
    bar.style.width = `${Math.abs(value) * 50}%`;
    bar.style.left = value < 0 ? `${50 - Math.abs(value) * 50}%` : "50%";
    bar.style.background = value < 0 ? "#ff7484" : "#75e3bd";
  }
}

function drawFitness() {
  const { context: ctx, width, height } = fitCanvas(fitnessCanvas);
  if (!width || !height) return;
  ctx.clearRect(0, 0, width, height);
  const values = state.history;
  if (values.length < 1) return;
  const min = Math.min(0, ...values);
  const max = Math.max(1, ...values);
  const range = Math.max(1, max - min);
  const padding = { left: 7, right: 7, top: 12, bottom: 10 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  ctx.strokeStyle = "rgba(134, 153, 183, 0.12)";
  ctx.lineWidth = 1;
  for (let i = 0; i < 3; i += 1) {
    const y = padding.top + (plotHeight * i) / 2;
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
  }
  const gradient = ctx.createLinearGradient(0, padding.top, 0, height);
  gradient.addColorStop(0, "rgba(117, 227, 189, 0.28)");
  gradient.addColorStop(1, "rgba(117, 227, 189, 0)");
  ctx.beginPath();
  values.forEach((value, index) => {
    const x = padding.left + (values.length === 1 ? 0 : (index / (values.length - 1)) * plotWidth);
    const y = padding.top + plotHeight - ((value - min) / range) * plotHeight;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  const lastX = padding.left + (values.length === 1 ? 0 : plotWidth);
  ctx.lineTo(lastX, height - padding.bottom);
  ctx.lineTo(padding.left, height - padding.bottom);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();
  ctx.beginPath();
  values.forEach((value, index) => {
    const x = padding.left + (values.length === 1 ? 0 : (index / (values.length - 1)) * plotWidth);
    const y = padding.top + plotHeight - ((value - min) / range) * plotHeight;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#75e3bd";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function renderExperiments(experiments) {
  const list = document.getElementById("experiments");
  document.getElementById("saved-count").textContent = String(experiments.length);
  list.replaceChildren();
  if (experiments.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No saved champions yet.";
    list.appendChild(empty);
    return;
  }
  for (const experiment of experiments) {
    const card = document.createElement("article");
    card.className = "experiment";
    const title = document.createElement("strong");
    title.textContent = experiment.name;
    const details = document.createElement("p");
    details.textContent = experiment.description || "Saved walker";
    const remove = document.createElement("button");
    remove.className = "delete-button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove ${experiment.name}`);
    remove.addEventListener("click", async () => {
      try {
        await api(`/api/experiments/${encodeURIComponent(experiment.id)}`, { method: "DELETE" });
        await loadExperiments();
      } catch (error) {
        message.textContent = error.message;
      }
    });
    card.append(title, details, remove);
    list.appendChild(card);
  }
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}

async function loadExperiments() {
  const experiments = await api("/api/experiments");
  renderExperiments(experiments);
}

async function saveChampion() {
  if (!state.champion) return;
  const saveButton = document.getElementById("save-button");
  saveButton.disabled = true;
  try {
    await api("/api/experiments", {
      method: "POST",
      body: JSON.stringify({
        name: `Walker · Gen ${state.championGeneration} · ${state.bestFitness.toFixed(1)} fitness`,
        description: `Champion from generation ${state.championGeneration}. Best recorded fitness: ${state.bestFitness.toFixed(2)}. The brain has 5 sensor inputs, 8 hidden neurons, and 2 leg motors.`,
      }),
    });
    await loadExperiments();
    message.textContent = "Champion saved to your lab notes.";
  } catch (error) {
    message.textContent = error.message;
  } finally {
    saveButton.disabled = false;
  }
}

function animate() {
  if (state.champion && state.animation) {
    const wasAlive = state.animation.alive;
    const outputs = stepWalker(state.champion, state.animation, STEP);
    if (wasAlive && !state.animation.alive) {
      state.falls += 1;
      document.getElementById("falls").textContent = state.falls.toLocaleString();
      document.getElementById("walker-state").textContent = "Fell — resetting";
    } else if (!state.animation.alive) {
      state.animation = makeWalker();
    } else {
      document.getElementById("walker-state").textContent = state.running ? "Training" : "Walking";
    }
    document.getElementById("distance").textContent = `${state.animation.distance.toFixed(2)} m`;
    document.getElementById("top-speed").innerHTML = `${state.animation.topSpeed.toFixed(2)} <small>m/s</small>`;
    state.lastOutputs = outputs;
  } else {
    document.getElementById("walker-state").textContent = "Ready";
  }
  drawWalker();
  drawBrain();
  window.requestAnimationFrame(animate);
}

function trainingLoop() {
  if (!state.running) return;
  evolveOneGeneration();
  state.timer = window.setTimeout(trainingLoop, 180);
}

document.getElementById("train-button").addEventListener("click", (event) => {
  state.running = !state.running;
  event.currentTarget.innerHTML = state.running
    ? '<span class="button-icon">Ⅱ</span> Pause training'
    : '<span class="button-icon">▶</span> Start evolving';
  if (state.running) {
    message.textContent = "Evolution is running. The best brain is driving the walker live.";
    trainingLoop();
  } else {
    window.clearTimeout(state.timer);
    message.textContent = "Training paused. Evolve another generation or save your champion.";
  }
});

document.getElementById("evolve-button").addEventListener("click", evolveOneGeneration);
document.getElementById("save-button").addEventListener("click", saveChampion);

window.addEventListener("resize", () => {
  drawWalker();
  drawBrain();
  drawFitness();
});

state.population = makeInitialPopulation();
window.requestAnimationFrame(animate);
drawFitness();
api("/api/health")
  .then(() => {
    document.getElementById("connection").textContent = "LAB ONLINE";
    document.querySelector(".live-status").classList.add("is-online");
    return loadExperiments();
  })
  .catch((error) => {
    document.getElementById("connection").textContent = "BACKEND OFFLINE";
    message.textContent = `Could not connect to the lab backend: ${error.message}`;
  });
