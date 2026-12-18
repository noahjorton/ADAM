from adam.mind.knowledge.knowledge import Knowledge

knowledge = Knowledge()

# Create a source memory
knowledge.remember("M1", "ADAM observes a bird.")

# Create A, supported by M1
knowledge.believe("A", "ADAM believes it saw a bird.", ["M1"])

# Create B, derived from A
knowledge.derive("B", "ADAM concludes something from A.", ["A"])

# Forget A. B should also be forgotten.
knowledge.forget("A")

print("After forgetting A:")
print("Active beliefs:", knowledge.beliefs.keys())
print("Forgotten beliefs:", knowledge.forgotten.keys())

# Attempt to recover B before A
try:
    knowledge.recover("B")
    print("B was recovered.")
except ValueError as error:
    print("B recovery rejected:", error)

print("\nRecover A:")
knowledge.recover("A")

print("Active beliefs:", knowledge.beliefs.keys())
print("Forgotten beliefs:", knowledge.forgotten.keys())