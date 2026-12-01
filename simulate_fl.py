import subprocess
import time
import sys
import psutil

# Function to kill existing node processes on port 3001
def kill_port_3001():
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if 'node' in proc.info['name'].lower():
                for conn in proc.connections(kind='inet'):
                    if conn.laddr.port == 3001:
                        print(f"Killing existing node process on port 3001 (PID {proc.pid})")
                        proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, AttributeError):
            pass

kill_port_3001()
time.sleep(1)

print("🚀 Starting Blockchain Aggregator (server.js)...")
server_process = subprocess.Popen(
    ['node', 'server.js'], 
    stdout=subprocess.PIPE, 
    stderr=subprocess.PIPE, 
    text=True
)

time.sleep(3) # Wait for server to start

hospitals = ['Apollo_Hospital', 'Fortis_Hospital']
processes = []

print(f"🏥 Launching {len(hospitals)} hospital nodes concurrently...\n")
for h in hospitals:
    p = subprocess.Popen(
        [sys.executable, 'hospital_client.py', h], 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE, 
        text=True
    )
    processes.append((h, p))
    print(f"  -> Started {h} node (PID {p.pid})")

# Wait for them to finish
for h, p in processes:
    p.wait()
    out, err = p.communicate()
    print(f"\n✅ --- {h} Node Finished ---")
    
    # Just print the last few lines of output to show it worked
    lines = out.strip().split('\n')
    for line in lines[-5:]:
        print(f"    {line}")

print("\n🛑 Terminating Blockchain Aggregator...")
server_process.terminate()

print("\n🎉 Federated Learning Simulation Complete! Check the React UI Ledger to see the blocks.")
