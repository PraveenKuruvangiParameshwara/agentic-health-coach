"""
MyOura — Health Intelligence Platform
Entry point. Use the subcommands below to launch individual services.

Available services:
  bot        Terminal conversational bot (all 10 agents, optional Qwen3Guard)
  api        FastAPI backend server
  dashboard  Streamlit monitoring dashboard (standalone, reads Parquet directly)
  java       Java web UI on :8080 (JDK 17+; starts the API if it isn't running)
  data       Generate sample Parquet data

Examples:
  python main.py bot                          # launch bot (user_001)
  python main.py bot --user user_002          # specific user
  python main.py bot --guardrail              # Qwen3Guard active blocking
  python main.py bot --shadow-guard           # Qwen3Guard shadow mode
  python main.py bot --list-users             # list available users
  python main.py api                          # start FastAPI on :8000
  python main.py dashboard                    # start Streamlit on :8501
  python main.py java                         # start Java UI on :8080 (+ API on :8000)
  python main.py data                         # generate sample Parquet files
"""
import sys


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd  = sys.argv[1]
    rest = sys.argv[2:]

    if cmd == "bot":
        from bot.myoura_bot import main as bot_main
        sys.argv = ["myoura_bot"] + rest
        bot_main()

    elif cmd == "api":
        import uvicorn
        uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

    elif cmd == "dashboard":
        import subprocess
        subprocess.run(["streamlit", "run", "streamlit_app/app.py"])

    elif cmd == "java":
        import os, shutil, socket, subprocess, time
        if not shutil.which("java"):
            sys.exit("Java 17+ not found. Install a JDK (e.g. Temurin 21) and retry.")
        api = None
        with socket.socket() as sk:
            api_up = sk.connect_ex(("127.0.0.1", 8000)) == 0
        if not api_up:
            api = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000"])
            for _ in range(60):  # wait up to ~60s for the API to accept connections
                with socket.socket() as sk:
                    if sk.connect_ex(("127.0.0.1", 8000)) == 0:
                        break
                time.sleep(1)
        try:
            subprocess.run(["java", "java-app/src/MyOuraServer.java"], env={**os.environ})
        except KeyboardInterrupt:
            pass
        finally:
            if api:
                api.terminate()

    elif cmd == "data":
        from databricks.loaders.load_sample_data import main as data_main
        data_main()

    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)


if __name__ == "__main__":
    main()
