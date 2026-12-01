/**
 * Reinforcement-learning control surface for Fluid Table Tennis.
 *
 * Loaded after main.js. Instead of relying on requestAnimationFrame and
 * sleeping in Python, the RL environment drives the simulation frame by frame
 * through window.__rl. This makes stepping deterministic (a step is an exact
 * number of physics frames) and removes the wall-clock from the training loop.
 *
 * The API is intentionally small:
 *   __rl.manual          stop main.js' animation loop when true
 *   __rl.reset(seed)     deterministic restart, skips the 4 s countdown
 *   __rl.step(action, n) apply keys, advance n frames, return state
 *   __rl.state()         read the full game state as one object
 */
(function () {
  "use strict";

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  var originalRandom = Math.random;

  function state() {
    var canvas = document.getElementById("canvas");
    var width = canvas.width;
    var height = canvas.height;
    var ballX = pong.ball.x;
    var ballY = pong.ball.y;

    // The fluid velocity field is what continuously bends the ball, so the
    // policy must be able to see it at the ball's position.
    var fluidX = 0;
    var fluidY = 0;
    var fluidField = field.getField ? field.getField() : null;
    if (fluidField) {
      var ix = Math.round(ballX);
      var iy = Math.round(ballY);
      if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
        fluidX = fluidField.getXVelocity(ix, iy);
        fluidY = fluidField.getYVelocity(ix, iy);
      }
    }

    return {
      W: width,
      H: height,
      ball: {
        x: ballX,
        y: ballY,
        vx: pong.ball.vx,
        vy: pong.ball.vy,
        radius: pong.ball.radius,
        out: !!pong.ball.out
      },
      player: {
        x: pong.player.x,
        y: pong.player.y,
        vy: pong.player.vy,
        width: pong.player.width,
        height: pong.player.height,
        life: pong.player.life,
        suck: !!pong.player.suck,
        push: !!pong.player.push,
        collisions: pong.player.collision_counter || 0
      },
      ai: {
        x: pong.ai.x,
        y: pong.ai.y,
        vy: pong.ai.vy,
        width: pong.ai.width,
        height: pong.ai.height,
        life: pong.ai.life,
        collisions: pong.ai.collision_counter || 0
      },
      fluid: { x: fluidX, y: fluidY },
      suck_counter_1: suck_counter_1,
      suck_counter_2: suck_counter_2,
      ball_caught: !!ball_caught,
      display: !!pong.display,
      running: !!running
    };
  }

  function reset(seed) {
    if (seed === undefined || seed === null) {
      seed = (Math.random() * 0x7fffffff) | 0;
    }
    Math.random = mulberry32(seed);

    restart();                 // field.reset(), pong.init(), clears counters
    counter.run_coul = false;  // skip the 4 s countdown
    pong.display = true;
    running = true;

    // Clear input state carried over from the previous episode.
    var keys = pong.keyMap;
    keys.up.on = false;
    keys.down.on = false;
    keys.left.on = false;
    keys.right.on = false;
    pong.player.suck = false;
    pong.player.push = true;
    pong.ai.suck = false;
    pong.ai.push = true;

    // pong.init() does not reset velocities, so a stale paddle velocity would
    // leak into the first observation of the next episode.
    pong.player.vy = 0;
    pong.player.ay = 0;
    pong.ai.vy = 0;
    pong.ai.ay = 0;

    // explode() injects a fluid jet at the ball's *previous* exit position
    // whenever ball.out is set, and only clears it 12 frames later. A ball
    // that was out at the end of the previous episode would therefore bend the
    // new episode's first frames.
    pong.ball.out = false;
    pong.ball.xo = 0;
    pong.ball.yo = 0;
    pong.player.out = false;
    pong.ai.out = false;
    pong.player.vx = 0;
    pong.ai.vx = 0;
    pong.player.stream = [0, 0, 0];
    pong.ai.stream = [0, 0, 0];
    pong.ball.stream = [0, 0, 0];

    // Make rendering deterministic too (the palette animates over time).
    colors.distanceRotators = [0, 201, 401];
    counter.coul = 0;
    counter.coul_incr = 0;

    // Globals that restart() does not touch.
    suck_on = false;
    suck_on2 = false;
    ball_caught = false;
    ball_caught2 = false;
    ball_counter = 0;
    fps = 0;

    // Draw the initial frame so pixel observations are not a blank canvas.
    pong.render();

    return state();
  }

  function step(action, frames, drawHud) {
    var keys = pong.keyMap;
    keys.up.on = !!(action && action.up);
    keys.down.on = !!(action && action.down);
    keys.right.on = !!(action && action.push);
    keys.left.on = !!(action && action.suck);

    var n = frames | 0;
    if (n <= 0) {
      n = 1;
    }

    for (var i = 0; i < n; i++) {
      if (!running) {
        break;
      }
      field.update();  // physics + fluid + ball/fluid coupling
      pong.loop();     // paddle/ball physics + render
      if (drawHud) {
        notify();
        drawSuck();
        drawLives();
      }
    }
    return state();
  }

  window.__rl = {
    manual: /[?&]rl=1\b/.test(window.location.search),
    reset: reset,
    step: step,
    state: state,
    seed: null,
    restoreRandom: function () {
      Math.random = originalRandom;
    }
  };
})();
