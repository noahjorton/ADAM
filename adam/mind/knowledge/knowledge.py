# Knowledge is the in-memory model of experiences, beliefs, and their dependencies.

class Knowledge:
    # Store initialization: active and reversibly forgotten knowledge.
    def __init__(self):
        self.memories = {}
        self.beliefs = {}
        self.relationships = {}
        self.forgotten = {}
        self.forgotten_relationships = {}
        self.forgotten_memories = {}
        self.memory_relationships = {}
        self.forgotten_memory_relationships = {}

    # Episodic memory: store and connect experiences.
    def remember(self, memory_id, information):
        self.memories[memory_id] = information

    # Belief formation: propositions may be grounded in remembered experiences.
    def believe(self, belief_id, information, source_memories=None):
        source_memories = source_memories or []

        for memory_id in source_memories:
            if memory_id not in self.memories:
                raise ValueError(f"Unknown memory: {memory_id}")

        self.beliefs[belief_id] = {
            "information": information,
            "source_memories": source_memories,
            "derived_from": []
        }
    # Relationship graph: belief links and memory links are separate.
    def relate(self, first_id, second_id, relationship):
        if first_id not in self.beliefs:
            raise ValueError(f"Unknown belief: {first_id}")

        if second_id not in self.beliefs:
            raise ValueError(f"Unknown belief: {second_id}")

        self.relationships[(first_id, second_id)] = relationship

    def relate_memories(self, first_id, second_id, relationship):
        if first_id not in self.memories:
            raise ValueError(f"Unknown memory: {first_id}")

        if second_id not in self.memories:
            raise ValueError(f"Unknown memory: {second_id}")

        self.memory_relationships[(first_id, second_id)] = relationship

    # Retrieval and revision: inspect or update active knowledge.
    def recall(self, memory_id):
        return self.memories.get(memory_id)

    def consider(self, belief_id):
        return self.beliefs.get(belief_id)

    def revise(self, belief_id, new_information, source_memories=None):
        if belief_id not in self.beliefs:
            raise ValueError(f"Unknown belief: {belief_id}")

        source_memories = source_memories or []

        for memory_id in source_memories:
            if memory_id not in self.memories:
                raise ValueError(f"Unknown memory: {memory_id}")

        self.beliefs[belief_id] = {
            "information": new_information,
            "source_memories": source_memories,
            "derived_from": []
        }

    def derive(self, belief_id, information, source_beliefs):
        for source in source_beliefs:
            if source not in self.beliefs:
                raise ValueError(f"Unknown belief: {source}")

        self.beliefs[belief_id] = {
            "information": information,
            "source_memories": [],
            "derived_from": source_beliefs
        }

    # Reversible forgetting: move dependent knowledge into recoverable storage.
    def forget(self, belief_id):
        if belief_id not in self.beliefs:
            raise ValueError(f"Unknown belief: {belief_id}")

        to_forget = {belief_id}
        memories_to_forget = set()

        changed = True
        while changed:
            changed = False

            # Find memories belonging to affected beliefs
            for current_id in to_forget:
                if current_id in self.beliefs:
                    for memory_id in self.beliefs[current_id].get(
                        "source_memories", []
                    ):
                        if memory_id not in memories_to_forget:
                            memories_to_forget.add(memory_id)
                            changed = True

            # Find every belief dependent on affected memories or beliefs
            for current_id, belief in self.beliefs.items():
                if current_id in to_forget:
                    continue

                belief_memories = set(
                    belief.get("source_memories", [])
                )
                belief_dependencies = set(
                    belief.get("derived_from", [])
                )

                if (
                    belief_memories.intersection(memories_to_forget)
                    or belief_dependencies.intersection(to_forget)
                ):
                    to_forget.add(current_id)
                    changed = True

        # Move affected belief relationships
        for key in list(self.relationships):
            if key[0] in to_forget or key[1] in to_forget:
                self.forgotten_relationships[key] = (
                    self.relationships.pop(key)
                )

        # Move affected memory relationships
        for key in list(self.memory_relationships):
            if (
                key[0] in memories_to_forget
                or key[1] in memories_to_forget
            ):
                self.forgotten_memory_relationships[key] = (
                    self.memory_relationships.pop(key)
                )

        # Move memories into forgotten storage
        for memory_id in memories_to_forget:
            if memory_id in self.memories:
                self.forgotten_memories[memory_id] = (
                    self.memories.pop(memory_id)
                )

        # Move beliefs into forgotten storage
        for current_id in to_forget:
            if current_id in self.beliefs:
                self.forgotten[current_id] = (
                    self.beliefs.pop(current_id)
                )

    # Recovery: restore only when foundational knowledge is available.
    def recover(self, belief_id):
        if belief_id not in self.forgotten:
            raise ValueError(f"Unknown forgotten belief: {belief_id}")

        belief = self.forgotten[belief_id]

        source_memories = set(belief.get("source_memories", []))
        dependencies = set(belief.get("derived_from", []))

        available_memories = set(self.memories) | set(self.forgotten_memories)
        available_beliefs = set(self.beliefs) | set(self.forgotten)

        if not source_memories.issubset(available_memories):
            raise ValueError(
                f"Cannot recover {belief_id}: a source memory is missing."
            )

        if not dependencies.issubset(available_beliefs):
            raise ValueError(
                f"Cannot recover {belief_id}: a foundational belief is missing."
            )

        if not dependencies.issubset(self.beliefs):
            raise ValueError(
                f"Cannot recover {belief_id}: a foundational belief is still forgotten."
            )

        to_recover = {belief_id}
        memories_to_recover = set()

        changed = True
        while changed:
            changed = False

            # Find source memories belonging to recovering beliefs
            for current_id in to_recover:
                if current_id in self.forgotten:
                    for memory_id in self.forgotten[current_id].get(
                        "source_memories", []
                    ):
                        if memory_id not in memories_to_recover:
                            memories_to_recover.add(memory_id)
                            changed = True

                       # Find other beliefs connected to the recovering structure
            for current_id, belief in self.forgotten.items():
                if current_id in to_recover:
                    continue

                dependencies = set(
                    belief.get("derived_from", [])
                )
                source_memories = set(
                    belief.get("source_memories", [])
                )

                connected = (
                    bool(dependencies.intersection(to_recover))
                    or bool(source_memories.intersection(memories_to_recover))
                )

                foundations_available = (
                    dependencies.issubset(
                        set(self.beliefs) | to_recover
                    )
                    and source_memories.issubset(
                        set(self.memories) | memories_to_recover
                    )
                )

                if connected and foundations_available:
                    to_recover.add(current_id)
                    changed = True

        # Restore source memories
        for memory_id in memories_to_recover:
            if memory_id in self.forgotten_memories:
                self.memories[memory_id] = (
                    self.forgotten_memories.pop(memory_id)
                )

        # Restore beliefs
        for current_id in to_recover:
            self.beliefs[current_id] = self.forgotten.pop(current_id)

        # Restore belief relationships when both beliefs are active
        for key in list(self.forgotten_relationships):
            if key[0] in self.beliefs and key[1] in self.beliefs:
                self.relationships[key] = (
                    self.forgotten_relationships.pop(key)
                )

        # Restore memory relationships when both memories are active
        for key in list(self.forgotten_memory_relationships):
            if key[0] in self.memories and key[1] in self.memories:
                self.memory_relationships[key] = (
                    self.forgotten_memory_relationships.pop(key)
                )

    # Permanent erasure: delete the dependency closure and its relationships.
    def forget_permanently(self, belief_id):
        all_beliefs = {**self.beliefs, **self.forgotten}

        if belief_id not in all_beliefs:
            raise ValueError(f"Unknown belief: {belief_id}")

        to_erase = {belief_id}
        memories_to_erase = set()

        changed = True
        while changed:
            changed = False

            all_beliefs = {**self.beliefs, **self.forgotten}

            # Find source memories belonging to affected beliefs
            for current_id in to_erase:
                if current_id in all_beliefs:
                    for memory_id in all_beliefs[current_id].get(
                        "source_memories", []
                    ):
                        if memory_id not in memories_to_erase:
                            memories_to_erase.add(memory_id)
                            changed = True

            # Find every belief dependent on affected memories or beliefs
            for current_id, belief in all_beliefs.items():
                if current_id in to_erase:
                    continue

                belief_memories = set(
                    belief.get("source_memories", [])
                )
                belief_dependencies = set(
                    belief.get("derived_from", [])
                )

                if (
                    belief_memories.intersection(memories_to_erase)
                    or belief_dependencies.intersection(to_erase)
                ):
                    to_erase.add(current_id)
                    changed = True

        # Permanently erase affected beliefs
        for current_id in to_erase:
            self.beliefs.pop(current_id, None)
            self.forgotten.pop(current_id, None)

        # Permanently erase source memories
        for memory_id in memories_to_erase:
            self.memories.pop(memory_id, None)
            self.forgotten_memories.pop(memory_id, None)

        # Permanently erase relationships involving affected beliefs
        for relationships in (
            self.relationships,
            self.forgotten_relationships
        ):
            for key in list(relationships):
                if key[0] in to_erase or key[1] in to_erase:
                    del relationships[key]

        # Permanently erase relationships involving affected memories
        for relationships in (
            self.memory_relationships,
            self.forgotten_memory_relationships
        ):
            for key in list(relationships):
                if (
                    key[0] in memories_to_erase
                    or key[1] in memories_to_erase
                ):
                    del relationships[key]