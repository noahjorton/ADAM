"""ADAM's runtime coordinator.

The core starts and stops Mind and independent organs. Eyes runs on its own
worker thread and sends observations into Mind's visual-memory faculty.
"""

# Runtime primitives for non-blocking organ execution and shutdown.
from pathlib import Path
from threading import Thread

from adam.eyes import Eyes
from adam.mind.mind import Mind


class ADAMCore:
    """Own system lifecycle and connect independent organs to Mind."""

    def __init__(
        self,
        camera="/dev/video10",
        enable_eyes: bool = True,
        visual_memory_path: str | Path = "~/.adam/visual_memory.sqlite3",
        eyes=None,
    ):
        # Runtime configuration and observable component state.
        self.camera = camera
        self.enable_eyes = enable_eyes
        self.initialized = False
        self.components = {}
        self.organ_errors = {}
        self._eyes_worker = None
        self._provided_eyes = eyes

        # Mind receives the path for durable episodic visual memory.
        self.components["mind"] = Mind(visual_memory_path=visual_memory_path)

    # Startup: initialize Mind first, then attach Eyes to its memory callback.
    def initialize(self):
        if self.initialized:
            return

        mind = self.components["mind"]
        mind.initialize()

        if self.enable_eyes:
            try:
                eyes = self._provided_eyes or Eyes(source=f"camera_{self.camera}")
                self.components["eyes"] = eyes
                visual_memory = mind.faculties["memory"]

                # Daemon worker keeps camera acquisition independent of Mind.
                self._eyes_worker = Thread(
                    target=self._run_eyes,
                    args=(eyes, visual_memory.observe),
                    name="adam-eyes",
                    daemon=True,
                )
                self._eyes_worker.start()
            except Exception as error:
                # Missing model files or optional packages must not kill Mind.
                self.organ_errors["eyes"] = error
                print(f"Eyes unavailable: {error}")

        self.initialized = True
        print("ADAM initialized.")

    # Worker boundary: surface camera/runtime failures without killing ADAM.
    def _run_eyes(self, eyes, on_observation):
        try:
            eyes.run(on_observation, camera=self.camera)
        except Exception as error:
            self.organ_errors["eyes"] = error
            print(f"Eyes stopped: {error}")

    # Shutdown: stop sensory work before closing the memory database.
    def shutdown(self):
        eyes = self.components.get("eyes")
        if eyes is not None:
            eyes.stop()

        if self._eyes_worker is not None:
            self._eyes_worker.join(timeout=5)
            if self._eyes_worker.is_alive():
                self.organ_errors["eyes_shutdown"] = RuntimeError(
                    "Eyes worker did not stop within five seconds."
                )

        if eyes is not None:
            eyes.shutdown()

        mind = self.components.get("mind")
        if mind is not None:
            mind.shutdown()

        self.components.pop("eyes", None)
        self._eyes_worker = None
        self.initialized = False
        print("ADAM shut down.")
