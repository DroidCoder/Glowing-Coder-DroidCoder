const INPUTS = 18;
const HIDDEN = 16;
const OUTPUTS = 4;
const POPULATION_SIZE = 32;
const EPISODE_SECONDS = 6;
const STEP = 1 / 120;
const EPISODE_STEPS = Math.round(EPISODE_SECONDS / STEP);
const GRAVITY = 9.81;
const UPPER_LEG_LENGTH = 0.48;
const LOWER_LEG_LENGTH = 0.48;
const UPPER_LEG_MASS = 0.72;
const LOWER_LEG_MASS = 0.58;
const TORSO_MASS = 7;
const TOTAL_MASS = TORSO_MASS + 2 * (UPPER_LEG_MASS + LOWER_LEG_MASS);
const FOOT_RADIUS = 0.035;
const BODY_RADIUS = 0.11;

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
  lastOutputs: Array(OUTPUTS).fill(0),
  lastFrameTime: null,
  animationAccumulator: 0,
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
  genome.inputWeights[HIDDEN + 1] = 2;
  genome.outputWeights[0] = 1.5;
  genome.outputWeights[1] = -1.5;
  genome.outputWeights[2] = -1.1;
  genome.outputWeights[3] = 1.1;
  genome.outputWeights[OUTPUTS + 2] = 1.3;
  genome.outputWeights[OUTPUTS + 3] = 1.3;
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
    x: 0,
    y: 1.02,
    xVelocity: 0,
    yVelocity: 0,
    bodyPitch: 0.01,
    pitchVelocity: 0,
    leftHip: 0,
    leftHipVelocity: 0,
    leftKnee: 0.12,
    leftKneeVelocity: 0,
    rightHip: 0,
    rightHipVelocity: 0,
    rightKnee: 0.12,
    rightKneeVelocity: 0,
    leftFootContact: false,
    rightFootContact: false,
    topSpeed: 0,
    distance: 0,
    time: 0,
    groundedTime: 0,
    leanCost: 0,
    heightCost: 0,
    alive: true,
  };
}

function getSensors(walker) {
  return [
    Math.sin(walker.phase),
    Math.cos(walker.phase),
    clamp(walker.bodyPitch / 0.8, -1, 1),
    clamp(walker.pitchVelocity / 4, -1, 1),
    clamp(walker.xVelocity / 3, -1, 1),
    clamp(walker.yVelocity / 3, -1, 1),
    clamp((walker.y - 1.02) / 0.5, -1, 1),
    clamp(walker.x / 8, -1, 1),
    clamp(walker.leftHip / 1.1, -1, 1),
    clamp(walker.leftHipVelocity / 8, -1, 1),
    clamp(walker.leftKnee / 1.4, -1, 1),
    clamp(walker.leftKneeVelocity / 10, -1, 1),
    walker.leftFootContact ? 1 : -1,
    clamp(walker.rightHip / 1.1, -1, 1),
    clamp(walker.rightHipVelocity / 8, -1, 1),
    clamp(walker.rightKnee / 1.4, -1, 1),
    clamp(walker.rightKneeVelocity / 10, -1, 1),
    walker.rightFootContact ? 1 : -1,
  ];
}

function clamp(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}

function getFootKinematics(walker, side) {
  const hip = walker[`${side}Hip`];
  const knee = walker[`${side}Knee`];
  const hipRate = walker[`${side}HipVelocity`];
  const kneeRate = walker[`${side}KneeVelocity`];
  const upperAngle = hip - walker.bodyPitch;
  const lowerAngle = upperAngle + knee;
  const upperRate = walker.pitchVelocity + hipRate;
  const lowerRate = upperRate + kneeRate;
  const upperX = UPPER_LEG_LENGTH * Math.sin(upperAngle);
  const upperY = -UPPER_LEG_LENGTH * Math.cos(upperAngle);
  const lowerX = LOWER_LEG_LENGTH * Math.sin(lowerAngle);
  const lowerY = -LOWER_LEG_LENGTH * Math.cos(lowerAngle);
  const upperXDerivative = UPPER_LEG_LENGTH * Math.cos(upperAngle);
  const upperYDerivative = UPPER_LEG_LENGTH * Math.sin(upperAngle);
  const lowerXDerivative = LOWER_LEG_LENGTH * Math.cos(lowerAngle);
  const lowerYDerivative = LOWER_LEG_LENGTH * Math.sin(lowerAngle);
  return {
    x: walker.x + upperX + lowerX,
    y: walker.y + upperY + lowerY,
    xVelocity: walker.xVelocity + upperXDerivative * upperRate + lowerXDerivative * lowerRate,
    yVelocity: walker.yVelocity + upperYDerivative * upperRate + lowerYDerivative * lowerRate,
    upperAngle,
    lowerAngle,
    upperRate,
    lowerRate,
    hipXDerivative: upperXDerivative + lowerXDerivative,
    hipYDerivative: upperYDerivative + lowerYDerivative,
    kneeXDerivative: lowerXDerivative,
    kneeYDerivative: lowerYDerivative,
  };
}

function stepWalker(genome, walker, dt) {
  if (!walker.alive) return Array(OUTPUTS).fill(0);
  const { outputs } = forward(genome, getSensors(walker));
  const left = getFootKinematics(walker, "left");
  const right = getFootKinematics(walker, "right");
  const forces = [];

  for (const [index, foot] of [left, right].entries()) {
    let normal = 0;
    let friction = 0;
    if (foot.y < FOOT_RADIUS) {
      normal = clamp((FOOT_RADIUS - foot.y) * 2200 - foot.yVelocity * 85, 0, 1400);
      friction = clamp(-foot.xVelocity * 24, -normal * 0.85, normal * 0.85);
    }
    forces.push({ normal, friction });
    if (index === 0) walker.leftFootContact = normal > 0;
    else walker.rightFootContact = normal > 0;
  }
  if (walker.leftFootContact || walker.rightFootContact) walker.groundedTime += dt;

  let horizontalForce = 0;
  let verticalForce = 0;
  let pitchTorque = TORSO_MASS * GRAVITY * 0.38 * Math.sin(walker.bodyPitch);
  const jointTorques = [
    { hip: 0, knee: 0 },
    { hip: 0, knee: 0 },
  ];

  for (const [index, foot] of [left, right].entries()) {
    const { normal, friction } = forces[index];
    horizontalForce += friction;
    verticalForce += normal;
    const hipContactTorque = friction * foot.hipXDerivative + normal * foot.hipYDerivative;
    const kneeContactTorque = friction * foot.kneeXDerivative + normal * foot.kneeYDerivative;
    pitchTorque -= hipContactTorque;
    jointTorques[index].hip += hipContactTorque;
    jointTorques[index].knee += kneeContactTorque;

    const upperGravity = -GRAVITY * (
      UPPER_LEG_MASS * UPPER_LEG_LENGTH * 0.5 * Math.sin(foot.upperAngle)
      + LOWER_LEG_MASS * (
        UPPER_LEG_LENGTH * Math.sin(foot.upperAngle)
        + LOWER_LEG_LENGTH * 0.5 * Math.sin(foot.lowerAngle)
      )
    );
    const kneeGravity = -GRAVITY * LOWER_LEG_MASS * LOWER_LEG_LENGTH * 0.5 * Math.sin(foot.lowerAngle);
    pitchTorque -= upperGravity;
    jointTorques[index].hip += upperGravity;
    jointTorques[index].knee += kneeGravity;
  }

  const upperBodyY = walker.y + 0.86 * Math.cos(walker.bodyPitch);
  const upperBodyX = walker.x + 0.86 * Math.sin(walker.bodyPitch);
  const upperBodyXVelocity = walker.xVelocity + 0.86 * Math.cos(walker.bodyPitch) * walker.pitchVelocity;
  const upperBodyYVelocity = walker.yVelocity - 0.86 * Math.sin(walker.bodyPitch) * walker.pitchVelocity;
  const headY = walker.y + 1.05 * Math.cos(walker.bodyPitch);
  const headX = walker.x + 1.05 * Math.sin(walker.bodyPitch);
  const headXVelocity = walker.xVelocity + 1.05 * Math.cos(walker.bodyPitch) * walker.pitchVelocity;
  const headYVelocity = walker.yVelocity - 1.05 * Math.sin(walker.bodyPitch) * walker.pitchVelocity;
  const bodyContacts = [
    { height: walker.y, xVelocity: walker.xVelocity, yVelocity: walker.yVelocity, xArm: 0, yArm: 0 },
    { height: upperBodyY, xVelocity: upperBodyXVelocity, yVelocity: upperBodyYVelocity, xArm: upperBodyX - walker.x, yArm: upperBodyY - walker.y },
    { height: headY, xVelocity: headXVelocity, yVelocity: headYVelocity, xArm: headX - walker.x, yArm: headY - walker.y },
  ];
  for (const contact of bodyContacts) {
    if (contact.height >= BODY_RADIUS) continue;
    const normal = clamp((BODY_RADIUS - contact.height) * 2600 - contact.yVelocity * 95, 0, 1800);
    const friction = clamp(-contact.xVelocity * 28, -normal * 0.8, normal * 0.8);
    horizontalForce += friction;
    verticalForce += normal;
    pitchTorque += contact.yArm * friction - contact.xArm * normal;
  }

  const leftHipTorque = outputs[0] * 7.5;
  const leftKneeTorque = outputs[1] * 4.5;
  const rightHipTorque = outputs[2] * 7.5;
  const rightKneeTorque = outputs[3] * 4.5;
  const hipInertia = 0.47;
  const kneeInertia = 0.075;
  const pitchInertia = 1.8;
  const leftHipAcceleration = (jointTorques[0].hip + leftHipTorque - walker.leftHipVelocity * 0.75) / hipInertia;
  const leftKneeAcceleration = (jointTorques[0].knee + leftKneeTorque - walker.leftKneeVelocity * 0.42) / kneeInertia;
  const rightHipAcceleration = (jointTorques[1].hip + rightHipTorque - walker.rightHipVelocity * 0.75) / hipInertia;
  const rightKneeAcceleration = (jointTorques[1].knee + rightKneeTorque - walker.rightKneeVelocity * 0.42) / kneeInertia;

  walker.xVelocity += (horizontalForce / TOTAL_MASS - walker.xVelocity * 0.025) * dt;
  walker.yVelocity += (-GRAVITY + verticalForce / TOTAL_MASS) * dt;
  walker.pitchVelocity += (pitchTorque - walker.pitchVelocity * 0.65) / pitchInertia * dt;
  walker.leftHipVelocity += leftHipAcceleration * dt;
  walker.leftKneeVelocity += leftKneeAcceleration * dt;
  walker.rightHipVelocity += rightHipAcceleration * dt;
  walker.rightKneeVelocity += rightKneeAcceleration * dt;

  walker.xVelocity = clamp(walker.xVelocity, -4.2, 4.2);
  walker.yVelocity = clamp(walker.yVelocity, -12, 8);
  walker.pitchVelocity = clamp(walker.pitchVelocity, -14, 14);
  walker.leftHipVelocity = clamp(walker.leftHipVelocity, -12, 12);
  walker.rightHipVelocity = clamp(walker.rightHipVelocity, -12, 12);
  walker.leftKneeVelocity = clamp(walker.leftKneeVelocity, -14, 14);
  walker.rightKneeVelocity = clamp(walker.rightKneeVelocity, -14, 14);

  walker.x += walker.xVelocity * dt;
  walker.y += walker.yVelocity * dt;
  walker.bodyPitch += walker.pitchVelocity * dt;
  walker.leftHip = clamp(walker.leftHip + walker.leftHipVelocity * dt, -1.15, 1.15);
  walker.leftKnee = clamp(walker.leftKnee + walker.leftKneeVelocity * dt, -0.15, 1.65);
  walker.rightHip = clamp(walker.rightHip + walker.rightHipVelocity * dt, -1.15, 1.15);
  walker.rightKnee = clamp(walker.rightKnee + walker.rightKneeVelocity * dt, -0.15, 1.65);
  walker.phase += dt * 2 * Math.PI * 1.1;
  walker.time += dt;
  walker.distance = walker.x;
  walker.topSpeed = Math.max(walker.topSpeed, walker.xVelocity);
  walker.leanCost += Math.abs(walker.bodyPitch) * dt;
  walker.heightCost += Math.abs(walker.y - 1.02) * dt;

  if (!Number.isFinite(walker.y) || !Number.isFinite(walker.bodyPitch)) {
    walker.alive = false;
  } else if (walker.time > 0.2 && (walker.y < BODY_RADIUS + 0.025 || headY < BODY_RADIUS + 0.025)) {
    walker.alive = false;
  }
  return outputs;
}

function evaluate(genome) {
  const walker = makeWalker();
  for (let step = 0; step < EPISODE_STEPS && walker.alive; step += 1) {
    stepWalker(genome, walker, STEP);
  }
  const fitness = walker.distance * 2.5 + walker.time * 2.5 + walker.groundedTime * 1.2
    - walker.leanCost * 5 - walker.heightCost * 1.5;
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

  const horizon = height * 0.79;
  const distance = state.animation?.distance || 0;
  const gridOffset = (distance * 42) % 54;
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
  const scale = Math.min(height * 0.46, 155);
  const pelvisX = width * 0.46;
  const pelvisY = horizon - walker.y * scale;
  const torsoAngle = walker.bodyPitch;
  const shoulderX = pelvisX + Math.sin(torsoAngle) * 0.86 * scale;
  const shoulderY = pelvisY - Math.cos(torsoAngle) * 0.86 * scale;
  const headX = pelvisX + Math.sin(torsoAngle) * 1.05 * scale;
  const headY = pelvisY - Math.cos(torsoAngle) * 1.05 * scale;

  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const legs = [
    { side: "left", hip: walker.leftHip, knee: walker.leftKnee, color: "#b9a2ff" },
    { side: "right", hip: walker.rightHip, knee: walker.rightKnee, color: "#75e3bd" },
  ];
  for (const leg of legs) {
    const upperAngle = leg.hip - torsoAngle;
    const lowerAngle = upperAngle + leg.knee;
    const hipX = pelvisX + (leg.side === "left" ? -5 : 5);
    const kneeX = hipX + Math.sin(upperAngle) * UPPER_LEG_LENGTH * scale;
    const kneeY = pelvisY + Math.cos(upperAngle) * UPPER_LEG_LENGTH * scale;
    const footX = kneeX + Math.sin(lowerAngle) * LOWER_LEG_LENGTH * scale;
    const footY = kneeY + Math.cos(lowerAngle) * LOWER_LEG_LENGTH * scale;
    ctx.strokeStyle = leg.color;
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(hipX, pelvisY);
    ctx.lineTo(kneeX, kneeY);
    ctx.stroke();
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(kneeX, kneeY);
    ctx.lineTo(footX, footY);
    ctx.stroke();
    ctx.fillStyle = "#f4f3e8";
    ctx.beginPath();
    ctx.arc(kneeX, kneeY, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = walker[`${leg.side}FootContact`] ? "#ffc978" : leg.color;
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(footX, footY);
    ctx.lineTo(footX + 14, footY + 1);
    ctx.stroke();
  }

  ctx.strokeStyle = "#75e3bd";
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(pelvisX, pelvisY);
  ctx.lineTo(shoulderX, shoulderY);
  ctx.stroke();
  const armSwing = Math.sin(walker.phase) * 0.12;
  ctx.strokeStyle = "#75e3bd";
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(shoulderX, shoulderY + 10);
  ctx.lineTo(shoulderX - 18 + armSwing * scale, shoulderY + 34);
  ctx.lineTo(shoulderX - 18 + armSwing * scale, shoulderY + 47);
  ctx.moveTo(shoulderX, shoulderY + 10);
  ctx.lineTo(shoulderX + 18 - armSwing * scale, shoulderY + 34);
  ctx.lineTo(shoulderX + 18 - armSwing * scale, shoulderY + 47);
  ctx.stroke();
  ctx.fillStyle = "#f4f3e8";
  ctx.beginPath();
  ctx.arc(headX, headY, 11, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#151a26";
  ctx.beginPath();
  ctx.arc(headX + Math.cos(torsoAngle) * 4, headY + Math.sin(torsoAngle) * 4, 1.7, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#ffc978";
  ctx.beginPath();
  ctx.arc(pelvisX, pelvisY, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#8993aa";
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillText("ARTICULATED 2D PHYSICS", 16, height - 14);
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
  const walker = state.animation || makeWalker();
  const inputs = getSensors(walker);
  const genome = state.champion || makeGaitGenome();
  const { hidden, outputs } = forward(genome, inputs);
  updateSensorReadouts(walker);
  const layers = [
    { count: INPUTS, x: width * 0.12, values: inputs, color: "#75e3bd" },
    { count: HIDDEN, x: width * 0.51, values: hidden, color: "#b9a2ff" },
    { count: OUTPUTS, x: width * 0.88, values: outputs, color: "#ffc978" },
  ];
  const nodeY = (layer, index) => height * 0.5 + (index - (layer.count - 1) / 2) * Math.min(8, height / (layer.count + 1));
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
  for (let i = 0; i < OUTPUTS; i += 1) {
    const value = outputs[i];
    document.getElementById(`motor-value-${i}`).textContent = value.toFixed(2);
    const bar = document.getElementById(`motor-${i}`);
    bar.style.width = `${Math.abs(value) * 50}%`;
    bar.style.left = value < 0 ? `${50 - Math.abs(value) * 50}%` : "50%";
    bar.style.background = value < 0 ? "#ff7484" : "#75e3bd";
  }
}

function updateSensorReadouts(walker) {
  document.getElementById("pitch-readout").textContent = `${(walker.bodyPitch * 180 / Math.PI).toFixed(1)}°`;
  document.getElementById("pitch-sensor").textContent = walker.bodyPitch.toFixed(2);
  document.getElementById("position-sensor").textContent = walker.x.toFixed(2);
  document.getElementById("velocity-sensor").textContent = walker.xVelocity.toFixed(2);
  document.getElementById("left-hip-sensor").textContent = walker.leftHip.toFixed(2);
  document.getElementById("left-knee-sensor").textContent = walker.leftKnee.toFixed(2);
  document.getElementById("right-hip-sensor").textContent = walker.rightHip.toFixed(2);
  document.getElementById("right-knee-sensor").textContent = walker.rightKnee.toFixed(2);
  document.getElementById("contact-sensor").textContent = [
    walker.leftFootContact ? "L" : "",
    walker.rightFootContact ? "R" : "",
  ].filter(Boolean).join("+") || "AIR";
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
        description: `Champion from generation ${state.championGeneration}. Best recorded fitness: ${state.bestFitness.toFixed(2)}. The brain has 18 sensor inputs, 16 hidden neurons, and 4 hip/knee torque motors.`,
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

function animate(timestamp = performance.now()) {
  const elapsed = state.lastFrameTime === null ? 0 : Math.min((timestamp - state.lastFrameTime) / 1000, 0.1);
  state.lastFrameTime = timestamp;
  state.animationAccumulator += elapsed;

  while (state.animationAccumulator >= STEP) {
    if (state.champion && state.animation) {
      if (!state.animation.alive) state.animation = makeWalker();
      const wasAlive = state.animation.alive;
      state.lastOutputs = stepWalker(state.champion, state.animation, STEP);
      if (wasAlive && !state.animation.alive) {
        state.falls += 1;
        document.getElementById("falls").textContent = state.falls.toLocaleString();
        document.getElementById("walker-state").textContent = "Body hit the ground";
      } else {
        document.getElementById("walker-state").textContent = state.running ? "Training" : "Walking";
      }
    }
    state.animationAccumulator -= STEP;
  }
  if (state.animation) {
    document.getElementById("distance").textContent = `${state.animation.distance.toFixed(2)} m`;
    document.getElementById("top-speed").innerHTML = `${state.animation.topSpeed.toFixed(2)} <small>m/s</small>`;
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
