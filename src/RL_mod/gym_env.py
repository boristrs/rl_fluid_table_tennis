"""Gymnasium environment for the browser-based Plasma Pong game.

The environment drives the game deterministically. Instead of sleeping in
Python and hoping the browser rendered a frame, it calls ``window.__rl.step``
(see ``src/js/rl_api.js``), which advances an exact number of simulation frames
and returns the new state in the same WebDriver round trip. That removes the
wall-clock from the training loop and makes episodes reproducible.

Two observation modes are supported:

* ``"state"``: a normalized 28-value vector (see :mod:`RL_mod.state`). This is
  the recommended mode for the MLP policy.
* ``"pixels"``: the 96x96 RGB canvas. Expensive and visually noisy; kept for
  comparison.
"""

from __future__ import annotations

import base64
import io
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.support.ui import WebDriverWait

try:  # package import (RL_mod.gym_env)
    from .reward import RewardConfig, compute_reward
    from .state import STATE_DIM, encode_state
except ImportError:  # direct import (python src/RL_mod/gym_env.py)
    from reward import RewardConfig, compute_reward
    from state import STATE_DIM, encode_state


_CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    str(Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe"),
)
_EDGE_PATHS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    str(Path.home() / r"AppData\Local\Microsoft\Edge\Application\msedge.exe"),
)


def _resolve_browser(browser: str) -> str:
    """Pick a Chromium-based browser to drive."""
    if browser not in {"auto", "chrome", "edge"}:
        raise ValueError("browser must be 'auto', 'chrome' or 'edge'")
    if browser != "auto":
        return browser
    if any(Path(path).exists() for path in _CHROME_PATHS):
        return "chrome"
    if any(Path(path).exists() for path in _EDGE_PATHS):
        return "edge"
    raise RuntimeError(
        "Neither Chrome nor Edge was found. Install one, or pass browser='chrome'/"
        "browser='edge' explicitly. Selenium Manager downloads the matching driver "
        "on first run."
    )


def _build_driver(browser: str, headless: bool) -> webdriver.Remote:
    """Create a Chrome or Edge WebDriver with flags suitable for RL."""
    options = ChromeOptions() if browser == "chrome" else EdgeOptions()
    if headless:
        options.add_argument("--headless=new")
    for argument in (
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--window-size=448,700",
        "--mute-audio",
        "--log-level=3",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows",
    ):
        options.add_argument(argument)
    options.add_experimental_option("excludeSwitches", ["enable-logging"])

    if browser == "chrome":
        return webdriver.Chrome(options=options)
    return webdriver.Edge(options=options)


class _QuietHandler(SimpleHTTPRequestHandler):
    """Static handler that does not log every request."""

    def log_message(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401
        pass


_HTTP_LOCK = threading.Lock()
_HTTP_PORT: int | None = None


def _ensure_http_server(directory: Path) -> int:
    """Serve ``directory`` on a free localhost port, once per process."""
    global _HTTP_PORT
    with _HTTP_LOCK:
        if _HTTP_PORT is None:
            handler = partial(_QuietHandler, directory=str(directory))
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(
                target=server.serve_forever,
                name="plasma-pong-http",
                daemon=True,
            )
            thread.start()
            _HTTP_PORT = int(server.server_address[1])
        return _HTTP_PORT


class PlasmaPongEnv(gym.Env):
    """Gymnasium wrapper around the Plasma Pong browser game.

    Args:
        render_mode: ``"rgb_array"`` to expose pixels through ``render()``,
            ``"human"`` to watch the browser, or ``None``.
        max_steps: Maximum environment steps per episode (truncation).
        observation_mode: ``"state"`` (recommended) or ``"pixels"``.
        frame_skip: Number of 60 FPS game frames advanced per environment step.
            ``4`` gives a 15 Hz decision rate.
        headless: Run the browser headless. Defaults to ``True`` unless
            ``render_mode="human"``.
        browser: ``"auto"``, ``"chrome"`` or ``"edge"``.
        base_url: Serve the game from an existing URL. When omitted, a local
            static server for ``src/`` is started automatically.
        src_dir: Directory to serve when ``base_url`` is omitted.
        draw_hud: Redraw the suck/life bars each frame. Defaults to ``True`` for
            pixel observations and ``False`` for state observations.
        reward_config: Optional :class:`RewardConfig`.
        manual: Let the environment own the clock (default ``True``). Set to
            ``False`` for live play: the page keeps its own 60 FPS animation
            loop and Python only polls state and sets paddle inputs.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 60}

    def __init__(
        self,
        render_mode: str | None = None,
        max_steps: int = 3000,
        observation_mode: str = "state",
        frame_skip: int = 4,
        headless: bool | None = None,
        browser: str = "auto",
        base_url: str | None = None,
        src_dir: str | Path | None = None,
        draw_hud: bool | None = None,
        reward_config: RewardConfig | None = None,
        manual: bool = True,
    ) -> None:
        super().__init__()
        if observation_mode not in {"pixels", "state"}:
            raise ValueError("observation_mode must be 'pixels' or 'state'")
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")

        self.render_mode = render_mode
        self.max_steps = max_steps
        self.observation_mode = observation_mode
        self.frame_skip = frame_skip
        self.manual = manual
        self.reward_config = reward_config or RewardConfig()
        self.draw_hud = observation_mode == "pixels" if draw_hud is None else draw_hud
        if headless is None:
            headless = render_mode != "human"
        self.headless = headless

        self.h, self.w, self.c = 96, 96, 3
        if observation_mode == "state":
            self.observation_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(STATE_DIM,),
                dtype=np.float32,
            )
        else:
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=(self.h, self.w, self.c),
                dtype=np.uint8,
            )

        # [vertical, push, suck]; vertical: 0 = none, 1 = up, 2 = down.
        self.action_space = spaces.MultiDiscrete([3, 2, 2])

        if base_url is None:
            src = Path(src_dir) if src_dir else Path(__file__).resolve().parents[1]
            port = _ensure_http_server(src)
            base_url = f"http://127.0.0.1:{port}/"
        self.base_url = base_url if base_url.endswith("/") else base_url + "/"

        self.browser = _resolve_browser(browser)
        self.driver: webdriver.Remote | None = _build_driver(self.browser, headless)

        self._page_loaded = False
        self._prev_state: dict[str, Any] | None = None
        self.step_counter = 0
        self._episode_metrics: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    def _ensure_page(self) -> None:
        """Navigate to the game once and hand the clock to ``__rl`` when manual."""
        if self._page_loaded:
            return
        assert self.driver is not None
        self.driver.set_page_load_timeout(30)
        # ?rl=1 makes __rl.manual true at load time, so main.js' animation loop
        # never starts. Without it the game runs its own 60 FPS loop.
        query = "?rl=1" if self.manual else ""
        self.driver.get(self.base_url + query)
        WebDriverWait(self.driver, 20).until(
            lambda driver: driver.execute_script(
                "return !!(window.__rl && window.pong && window.field);"
            )
        )
        if self.manual:
            self.driver.execute_script("window.__rl.manual = true;")
        self._page_loaded = True

    @staticmethod
    def _action_to_js(action: np.ndarray) -> dict[str, bool]:
        vertical, push, suck = (int(value) for value in action)
        return {
            "up": vertical == 1,
            "down": vertical == 2,
            "push": bool(push),
            "suck": bool(suck),
        }

    @staticmethod
    def _metrics(raw: dict[str, Any]) -> dict[str, int]:
        return {
            "player_life": int(raw["player"]["life"]),
            "opponent_life": int(raw["ai"]["life"]),
            "player_collisions": int(raw["player"].get("collisions", 0)),
            "opponent_collisions": int(raw["ai"].get("collisions", 0)),
            "ball_caught": int(bool(raw["ball_caught"])),
            "suck_counter": int(raw["suck_counter_1"]),
            "player_suck": int(bool(raw["player"]["suck"])),
            "player_push": int(bool(raw["player"]["push"])),
        }

    @property
    def raw_state(self) -> dict[str, Any] | None:
        """The raw ``__rl.state()`` object from the last reset/step."""
        return self._prev_state

    def _encode(self, raw: dict[str, Any]) -> np.ndarray:
        if self.observation_mode == "state":
            return encode_state(raw)
        return self._grab_pixels()

    def _grab_pixels(self) -> np.ndarray:
        assert self.driver is not None
        data_url = self.driver.execute_script(
            "return document.getElementById('canvas').toDataURL('image/png');"
        )
        encoded = data_url.split(",", 1)[1]
        image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
        if image.size != (self.w, self.h):
            image = image.resize((self.w, self.h), Image.BILINEAR)
        return np.asarray(image, dtype=np.uint8)

    # ------------------------------------------------------------- live play
    def observe(self) -> dict[str, Any]:
        """Read the current raw state from a live (non-manual) game."""
        assert self.driver is not None
        self._ensure_page()
        raw = self.driver.execute_script("return window.__rl.state();")
        self._prev_state = raw
        self._episode_metrics = self._metrics(raw)
        return raw

    def set_ai_control(self, enabled: bool = True) -> None:
        """Let the model drive the right paddle (disables the built-in AI)."""
        assert self.driver is not None
        self._ensure_page()
        self.driver.execute_script("window.__rl.setAIControl(arguments[0]);", bool(enabled))

    def set_player_control(self, enabled: bool = True) -> None:
        """Mark the left paddle as model-driven (HUD label only)."""
        assert self.driver is not None
        self._ensure_page()
        self.driver.execute_script("window.__rl.setPlayerControl(arguments[0]);", bool(enabled))

    def set_ai_action(self, action: np.ndarray) -> None:
        assert self.driver is not None
        self.driver.execute_script(
            "window.__rl.setAIAction(arguments[0]);", self._action_to_js(action)
        )

    def set_player_action(self, action: np.ndarray) -> None:
        assert self.driver is not None
        self.driver.execute_script(
            "window.__rl.setPlayerAction(arguments[0]);", self._action_to_js(action)
        )

    # ---------------------------------------------------------------- gym API
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Restart the game deterministically and return the first observation."""
        super().reset(seed=seed)
        self._ensure_page()
        assert self.driver is not None

        if seed is None:
            game_seed = int(self.np_random.integers(0, 2**31 - 1))
        else:
            game_seed = int(seed) & 0x7FFFFFFF

        raw = self.driver.execute_script("return window.__rl.reset(arguments[0]);", game_seed)
        self._prev_state = raw
        self.step_counter = 0
        self._episode_metrics = self._metrics(raw)
        return self._encode(raw), {"seed": game_seed, **self._episode_metrics}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply an action, advance ``frame_skip`` frames, and return the result."""
        if not self.manual:
            raise RuntimeError(
                "step() needs manual=True; live games advance themselves, use "
                "observe()/set_*_action() instead"
            )
        if self._prev_state is None:
            raise RuntimeError("Call reset() before step()")
        assert self.driver is not None

        js_action = self._action_to_js(action)

        raw = self.driver.execute_script(
            "return window.__rl.step(arguments[0], arguments[1], arguments[2]);",
            js_action,
            self.frame_skip,
            self.draw_hud,
        )

        reward = compute_reward(self._prev_state, raw, self.reward_config)
        self.step_counter += 1

        terminated = (
            int(raw["player"]["life"]) <= 0 or int(raw["ai"]["life"]) <= 0 or not raw["display"]
        )
        truncated = self.step_counter >= self.max_steps and not terminated

        self._prev_state = raw
        self._episode_metrics = self._metrics(raw)
        info = dict(self._episode_metrics)
        return self._encode(raw), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Return the canvas pixels when ``render_mode == "rgb_array"``."""
        if self.render_mode == "rgb_array":
            return self._grab_pixels()
        return None

    def close(self) -> None:
        """Shut down the browser."""
        driver = self.driver
        self.driver = None
        if driver is not None:
            driver.quit()
