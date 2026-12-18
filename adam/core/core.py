from adam.mind.mind import Mind


class ADAMCore:
    def __init__(self):
        self.initialized = False
        self.components = {}

    def initialize(self):
        self.components["mind"] = Mind()
        self.components["mind"].initialize()

        self.initialized = True
        print("ADAM initialized.")

    def shutdown(self):
        for component_name, component in self.components.items():
            if hasattr(component, "shutdown"):
                component.shutdown()

        self.initialized = False
        print("ADAM shut down.")