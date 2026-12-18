class Mind:
    def __init__(self):
        self.initialized = False
        self.faculties = {}

    def register_faculty(self, name, faculty):
        if name in self.faculties:
            raise ValueError(f"Faculty already registered: {name}")

        self.faculties[name] = faculty

    def initialize(self):
        self.initialized = True
        print("Mind initialized.")

    def shutdown(self):
        self.initialized = False
        print("Mind shut down.")