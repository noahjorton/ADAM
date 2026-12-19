"""ADAM executable entry point."""

# Runtime loop: keep the process alive while independent organs operate.
import time

from adam.core.core import ADAMCore


def main():
    # Construct and initialize the complete runtime.
    adam = ADAMCore()
    adam.initialize()

    try:
        # The organ workers run independently; this thread supervises lifetime.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutdown requested.")
    finally:
        # Ensure databases, camera handles, and worker threads are closed.
        adam.shutdown()


# Script entry point.
if __name__ == "__main__":
    main()
