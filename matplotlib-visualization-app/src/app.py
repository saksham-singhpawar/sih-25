from flask import Flask, render_template, render_template_string, request, redirect, url_for, Response, jsonify
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import os
import io
import threading
import time
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from train_simulation_hybrid import (
    generate_realistic_tn_trains,
    TN_STATIONS,
    STATIONS,
    RealTimeScheduleDisplay,
    DELAY_EVENTS
)

app = Flask(__name__)

_latest_plot_data = None
_terminal_output = ""
_sim_complete = False
_simulation_data = {}
_live_lock = threading.Lock()
_sim_thread = None
_current_display = None

def _on_frame_callback(fig, payload):
    global _latest_plot_data, _simulation_data

    try:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100, 
                   facecolor='#0f1220', edgecolor='none')
        buf.seek(0)

        with _live_lock:
            _latest_plot_data = base64.b64encode(buf.getvalue()).decode()

            if payload and isinstance(payload, dict):
                _simulation_data.update({
                    'current_time': payload.get('time', 0),
                    'events_log': payload.get('eventslog', []),
                    'plot_ready': True
                })

    except Exception as e:
        print(f"Frame callback error: {e}")

def _run_simulation():
    global _terminal_output, _sim_complete, _current_display

    import contextlib
    from io import StringIO

    output_buffer = StringIO()

    try:
        with contextlib.redirect_stdout(output_buffer):
            print("Starting Tamil Nadu Railway Simulation...")

            all_trains = generate_realistic_tn_trains(12)
            print(f"Generated {len(all_trains)} trains")

            _current_display = RealTimeScheduleDisplay(all_trains, on_frame=_on_frame_callback)
            print("Display initialized")

            sim_time = 0.0
            delay_idx = 0

            while sim_time < 120 and not _sim_complete:

                if delay_idx < len(DELAY_EVENTS) and DELAY_EVENTS[delay_idx]["time"] <= sim_time:
                    event = DELAY_EVENTS[delay_idx]

                    for train in all_trains:
                        if train.id == event["train_id"]:
                            old_start = train.start
                            train.start = max(train.start, int(sim_time) + event["delay"])
                            train.update_actual(train.start)

                            print(f"DELAY: {event['train_id']} +{event['delay']}min - {event['reason']}")
                            break

                    delay_idx += 1

                if sim_time % 2 == 0:
                    _current_display.update_display(sim_time)

                if sim_time % 5 == 0:
                    active_trains = len([t for t in all_trains if t.start <= sim_time < t.end])
                    delayed_trains = len([t for t in all_trains if t.delay > 0])
                    total_delay = sum(t.delay for t in all_trains)

                    with _live_lock:
                        _simulation_data.update({
                            'current_time': sim_time,
                            'active_trains': active_trains,
                            'delayed_trains': delayed_trains,
                            'total_delay': total_delay
                        })

                    print(f"Time {sim_time:.0f}: {active_trains} active, {delayed_trains} delayed")

                sim_time += 1.0
                time.sleep(0.5)

            print("Simulation completed")

    except Exception as e:
        output_buffer.write(f"Error: {e}")
        print(f"Simulation error: {e}")

    with _live_lock:
        _terminal_output = output_buffer.getvalue()
        _sim_complete = True

@app.route('/')
def index():
    return '''<!DOCTYPE html>
<html>
<head>
    <title>Tamil Nadu Railway Scheduler</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            color: white;
            min-height: 100vh;
        }
        .header {
            background: rgba(255,255,255,0.1);
            padding: 3rem 0;
            text-align: center;
        }
        .header h1 {
            font-size: 3rem;
            font-weight: 300;
            margin: 0;
            background: linear-gradient(45deg, #4facfe, #00f2fe);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            padding: 4rem 2rem;
            text-align: center;
        }
        .card {
            background: rgba(255,255,255,0.05);
            border-radius: 20px;
            padding: 3rem;
            margin: 2rem 0;
        }
        .btn {
            display: inline-block;
            background: linear-gradient(45deg, #4facfe, #00f2fe);
            color: white;
            text-decoration: none;
            padding: 1rem 2rem;
            border-radius: 50px;
            font-weight: 600;
            font-size: 1.1rem;
            transition: transform 0.3s;
        }
        .btn:hover {
            transform: translateY(-2px);
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 2rem;
            margin-top: 3rem;
        }
        .stat {
            text-align: center;
            padding: 2rem;
            background: rgba(255,255,255,0.03);
            border-radius: 15px;
        }
        .stat-number {
            font-size: 2.5rem;
            font-weight: 700;
            color: #4facfe;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>Tamil Nadu Railway Scheduler</h1>
        <p>AI-Powered Train Scheduling System</p>
    </div>

    <div class="container">
        <div class="card">
            <h2>Real-Time Train Optimization</h2>
            <p>Advanced scheduling system for Tamil Nadu railways with delay management and optimization.</p>
            <a href="/simulation" class="btn">Start Simulation</a>
        </div>

        <div class="stats">
            <div class="stat">
                <div class="stat-number">10</div>
                <div>Railway Stations</div>
            </div>
            <div class="stat">
                <div class="stat-number">12</div>
                <div>Active Trains</div>
            </div>
            <div class="stat">
                <div class="stat-number">120</div>
                <div>Minutes Runtime</div>
            </div>
        </div>
    </div>
</body>
</html>'''

@app.route('/simulation')
def simulation():
    return '''<!DOCTYPE html>
<html>
<head>
    <title>Railway Simulation</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            color: white;
            min-height: 100vh;
        }
        .header {
            background: rgba(255,255,255,0.1);
            padding: 1.5rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            max-width: 1400px;
            margin: 0 auto;
            padding: 1.5rem 2rem;
        }
        .header h1 {
            font-size: 1.8rem;
            font-weight: 300;
            margin: 0;
            background: linear-gradient(45deg, #4facfe, #00f2fe);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .controls {
            display: flex;
            gap: 1rem;
            align-items: center;
        }
        .btn {
            background: linear-gradient(45deg, #4facfe, #00f2fe);
            color: white;
            border: none;
            padding: 0.75rem 1.5rem;
            border-radius: 25px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.3s;
        }
        .btn:hover:not(:disabled) {
            transform: translateY(-1px);
        }
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .btn-danger {
            background: linear-gradient(45deg, #ff6b6b, #ee5a52);
        }
        .btn-secondary {
            background: rgba(255,255,255,0.1);
        }
        .status {
            color: #4facfe;
            font-weight: 500;
        }
        .main-grid {
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
            display: grid;
            grid-template-columns: 2fr 1fr 1fr;
            gap: 2rem;
        }
        .panel {
            background: rgba(255,255,255,0.05);
            border-radius: 20px;
            padding: 2rem;
        }
        .panel h3 {
            margin: 0 0 1.5rem 0;
            font-weight: 300;
            color: #4facfe;
            font-size: 1.3rem;
        }
        .visualization {
            min-height: 400px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(0,0,0,0.2);
            border-radius: 15px;
        }
        .loading {
            opacity: 0.6;
            font-style: italic;
        }
        .simulation-plot {
            max-width: 100%;
            height: auto;
            border-radius: 15px;
        }
        .metrics {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            margin-bottom: 2rem;
        }
        .metric {
            background: rgba(255,255,255,0.03);
            padding: 1.5rem;
            border-radius: 15px;
            text-align: center;
        }
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: #4facfe;
            margin-bottom: 0.5rem;
        }
        .metric-label {
            opacity: 0.7;
            font-size: 0.9rem;
        }
        .events-log {
            height: 300px;
            overflow-y: auto;
            background: rgba(0,0,0,0.2);
            border-radius: 15px;
        }
        .event {
            padding: 1rem;
            border-bottom: 1px solid rgba(255,255,255,0.05);
        }
        .event-delay {
            border-left: 3px solid #ff6b6b;
        }
        .event-system {
            border-left: 3px solid #4facfe;
        }
        .event-time {
            color: #4facfe;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .event-message {
            margin-top: 0.5rem;
            opacity: 0.9;
        }
        .terminal {
            background: #000;
            color: #0f0;
            font-family: 'Courier New', monospace;
            padding: 1.5rem;
            border-radius: 15px;
            height: 200px;
            overflow-y: auto;
            font-size: 0.85rem;
            white-space: pre-wrap;
        }
        @media (max-width: 1200px) {
            .main-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>Tamil Nadu Railway Simulation</h1>
        <div class="controls">
            <button id="startBtn" class="btn" onclick="startSimulation()">Start Simulation</button>
            <button id="stopBtn" class="btn btn-danger" onclick="stopSimulation()" disabled>Stop</button>
            <button id="resetBtn" class="btn btn-secondary" onclick="resetSimulation()">Reset</button>
            <span class="status" id="status">Ready</span>
        </div>
    </div>

    <div class="main-grid">
        <div class="panel">
            <h3>Network Visualization</h3>
            <div class="visualization" id="visualization">
                <div class="loading">Click Start to begin simulation</div>
            </div>
        </div>

        <div class="panel">
            <h3>Live Metrics</h3>
            <div class="metrics">
                <div class="metric">
                    <div class="metric-value" id="currentTime">00:00</div>
                    <div class="metric-label">Current Time</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="activeTrains">0</div>
                    <div class="metric-label">Active Trains</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="delayedTrains">0</div>
                    <div class="metric-label">Delayed</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="totalDelay">0</div>
                    <div class="metric-label">Total Delay</div>
                </div>
            </div>
            <div style="opacity: 0.8;">
                <div>• Tamil Nadu Network: Ready</div>
                <div>• Delay Events: Configured</div>
                <div>• Optimization: Active</div>
            </div>
        </div>

        <div class="panel">
            <h3>Event Log</h3>
            <div class="events-log" id="eventsLog">
                <div class="event event-system">
                    <div class="event-time">[00:00]</div>
                    <div class="event-message">System ready</div>
                </div>
            </div>
        </div>

        <div class="panel" style="grid-column: span 3;">
            <h3>Terminal Output</h3>
            <div class="terminal" id="terminal">Ready to start simulation...</div>
        </div>
    </div>

    <script>
        let simulationRunning = false;
        let updateInterval = null;

        function startSimulation() {
            console.log("Starting simulation...");

            document.getElementById('startBtn').disabled = true;
            document.getElementById('stopBtn').disabled = false;
            document.getElementById('status').textContent = 'Starting...';

            addEvent('System', 'Starting Tamil Nadu railway simulation');

            fetch('/api/start', { 
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            })
            .then(response => {
                console.log("Response status:", response.status);
                return response.json();
            })
            .then(data => {
                console.log("Response data:", data);
                if (data.status === 'started') {
                    simulationRunning = true;
                    document.getElementById('status').textContent = 'Running';
                    updateInterval = setInterval(updateDisplay, 2000);
                    addEvent('System', 'Simulation started successfully');
                } else {
                    console.error('Failed to start simulation:', data);
                    document.getElementById('status').textContent = 'Error';
                    resetButtons();
                    addEvent('System', 'Failed to start simulation');
                }
            })
            .catch(error => {
                console.error('Error starting simulation:', error);
                document.getElementById('status').textContent = 'Error';
                resetButtons();
                addEvent('System', 'Network error during startup');
            });
        }

        function stopSimulation() {
            simulationRunning = false;
            clearInterval(updateInterval);
            document.getElementById('status').textContent = 'Stopped';
            resetButtons();
            addEvent('System', 'Simulation stopped');
        }

        function resetSimulation() {
            stopSimulation();
            document.getElementById('currentTime').textContent = '00:00';
            document.getElementById('activeTrains').textContent = '0';
            document.getElementById('delayedTrains').textContent = '0';
            document.getElementById('totalDelay').textContent = '0';
            document.getElementById('terminal').textContent = 'Ready to start simulation...';
            document.getElementById('visualization').innerHTML = '<div class="loading">Click Start to begin simulation</div>';
            document.getElementById('eventsLog').innerHTML = '<div class="event event-system"><div class="event-time">[00:00]</div><div class="event-message">System ready</div></div>';
            document.getElementById('status').textContent = 'Ready';
        }

        function resetButtons() {
            document.getElementById('startBtn').disabled = false;
            document.getElementById('stopBtn').disabled = true;
        }

        function addEvent(type, message) {
            const currentTime = document.getElementById('currentTime').textContent;
            const eventClass = type === 'Delay' ? 'event-delay' : 'event-system';

            const eventHtml = `
                <div class="event ${eventClass}">
                    <div class="event-time">[${currentTime}]</div>
                    <div class="event-message">${message}</div>
                </div>
            `;

            const eventsLog = document.getElementById('eventsLog');
            eventsLog.insertAdjacentHTML('afterbegin', eventHtml);

            while (eventsLog.children.length > 10) {
                eventsLog.removeChild(eventsLog.lastChild);
            }
        }

        function updateDisplay() {
            if (!simulationRunning) return;

            fetch('/api/plot')
                .then(response => response.json())
                .then(data => {
                    if (data.plot_data) {
                        document.getElementById('visualization').innerHTML = 
                            `<img src="data:image/png;base64,${data.plot_data}" class="simulation-plot" alt="Railway Network">`;
                    }
                })
                .catch(error => console.log('Plot update error:', error));

            Promise.all([
                fetch('/api/status').then(r => r.json()),
                fetch('/api/output').then(r => r.json())
            ]).then(([statusData, outputData]) => {
                if (statusData.current_time !== undefined) {
                    const minutes = Math.floor(statusData.current_time);
                    const seconds = Math.floor((statusData.current_time - minutes) * 60);
                    document.getElementById('currentTime').textContent = 
                        `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
                }

                if (statusData.active_trains !== undefined) {
                    document.getElementById('activeTrains').textContent = statusData.active_trains;
                }

                if (statusData.delayed_trains !== undefined) {
                    const newDelayed = statusData.delayed_trains;
                    const oldDelayed = parseInt(document.getElementById('delayedTrains').textContent);
                    document.getElementById('delayedTrains').textContent = newDelayed;

                    if (newDelayed > oldDelayed) {
                        addEvent('Delay', `${newDelayed - oldDelayed} additional trains delayed`);
                    }
                }

                if (statusData.total_delay !== undefined) {
                    document.getElementById('totalDelay').textContent = statusData.total_delay;
                }

                const terminal = document.getElementById('terminal');
                terminal.textContent = outputData.output || 'Simulation running...';
                terminal.scrollTop = terminal.scrollHeight;

                if (outputData.complete) {
                    simulationRunning = false;
                    document.getElementById('status').textContent = 'Completed';
                    clearInterval(updateInterval);
                    resetButtons();
                    addEvent('System', 'Simulation completed successfully');
                }
            }).catch(error => console.log('Update error:', error));
        }
    </script>
</body>
</html>'''

@app.route('/api/start', methods=['POST'])
def api_start():
    global _sim_thread, _sim_complete, _terminal_output, _simulation_data, _latest_plot_data

    print("API start called")

    if _sim_thread and _sim_thread.is_alive():
        return jsonify({'status': 'already_running'})

    _sim_complete = False
    _terminal_output = ""
    _simulation_data = {}
    _latest_plot_data = None

    try:
        _sim_thread = threading.Thread(target=_run_simulation, daemon=True)
        _sim_thread.start()
        print("Simulation thread started")

        return jsonify({'status': 'started'})
    except Exception as e:
        print(f"Error starting simulation: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/status')
def api_status():
    with _live_lock:
        return jsonify(_simulation_data)

@app.route('/api/output')
def api_output():
    with _live_lock:
        return jsonify({
            'output': _terminal_output,
            'complete': _sim_complete
        })

@app.route('/api/plot')
def api_plot():
    with _live_lock:
        return jsonify({
            'plot_data': _latest_plot_data,
            'plot_ready': _latest_plot_data is not None
        })

if __name__ == '__main__':
    print("Starting Flask app...")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
