"""
Runs SAL's engine WITHOUT the terminal interface and prints every step.
Use it to find out why something fails: errors show up as plain text.

    .\\venv_rocm\\Scripts\\python.exe check_engine.py
"""
import faulthandler
import time

faulthandler.enable()  # prints a trace if the GPU or a driver crashes the program

from sal_core import SalEngine

events = []


def show(kind, payload):
    events.append((kind, payload))
    print(f"[{kind}] {payload}", flush=True)


print("Starting the engine (the first run can take a while)...")
engine = SalEngine(show)
engine.load()

# Wait for the greeting: the engine goes speaking -> idle
start = time.time()
saw_speaking = False
while time.time() - start < 180:
    time.sleep(0.5)
    if engine.state == "speaking":
        saw_speaking = True
    if saw_speaking and engine.state == "idle":
        break
    if any(kind == "error" for kind, _ in events):
        break

if saw_speaking:
    print("\nSUCCESS: the engine loaded and SAL spoke the greeting.")
else:
    print("\nSAL did not speak. Look at the lines above, especially [error].")
