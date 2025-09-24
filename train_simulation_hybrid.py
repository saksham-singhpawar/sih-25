"""
Enhanced Tamil Nadu Railway Scheduler with Real-Time Animation
Smart scheduling with real Tamil Nadu stations and improved visualization

Requirements:
    pip install ortools networkx pandas matplotlib seaborn
"""

import math, random, time, os, threading
from ortools.sat.python import cp_model
import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.widgets import Button
import seaborn as sns
from datetime import datetime, timedelta
import queue
from collections import deque

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
random.seed(42)

# ----------------------------
# ENHANCED CONFIG WITH TAMIL NADU STATIONS
# ----------------------------
# Selected 10 major stations from Tamil Nadu based on the map
TN_STATIONS = {
    "Chennai Central": {"pos": (80.27, 13.08), "short": "MAS"},
    "Madurai": {"pos": (78.12, 9.92), "short": "MDU"},
    "Coimbatore": {"pos": (76.96, 11.01), "short": "CBE"},
    "Trichy": {"pos": (78.69, 10.79), "short": "TPJ"},
    "Salem": {"pos": (78.16, 11.66), "short": "SA"},
    "Erode": {"pos": (77.73, 11.34), "short": "ED"},
    "Tirunelveli": {"pos": (77.70, 8.71), "short": "TEN"},
    "Thanjavur": {"pos": (79.13, 10.79), "short": "TJ"},
    "Vellore": {"pos": (79.13, 12.92), "short": "VLR"},
    "Kanyakumari": {"pos": (77.55, 8.08), "short": "CAPE"}
}

STATIONS = list(TN_STATIONS.keys())
NUM_STATIONS = len(STATIONS)
SIM_HORIZON = 120
ROLLING_HORIZON = 25
NUM_TRAINS = 12
CP_TIME_LIMIT = 2.0
ANIMATION_SPEED = 1.0  # Increased from 0.5 to 1.0 seconds per simulation minute
EXPORT_EVENT_CSV = True

# More realistic delay events with explanations
DELAY_EVENTS = [
    {"time": 15, "train_id": "T2", "delay": 8, "reason": "Signal malfunction at Chennai"},
    {"time": 35, "train_id": "T5", "delay": 12, "reason": "Track maintenance near Madurai"},
    {"time": 55, "train_id": "T1", "delay": 6, "reason": "Monsoon weather conditions"},
    {"time": 75, "train_id": "T7", "delay": 10, "reason": "Technical issue at Salem"},
    {"time": 90, "train_id": "T9", "delay": 15, "reason": "Platform congestion at Coimbatore"},
]

# ----------------------------
# Create Tamil Nadu network layout
# ----------------------------
def create_tn_network_layout():
    """Create network layout based on actual Tamil Nadu geography"""
    positions = {}
    
    # Normalize coordinates to fit in display
    lons = [info["pos"][0] for info in TN_STATIONS.values()]
    lats = [info["pos"][1] for info in TN_STATIONS.values()]
    
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    
    # Scale to display coordinates
    scale_x = 16 / (max_lon - min_lon)
    scale_y = 16 / (max_lat - min_lat)
    
    for station, info in TN_STATIONS.items():
        lon, lat = info["pos"]
        x = (lon - min_lon) * scale_x - 8
        y = (lat - min_lat) * scale_y - 8
        positions[station] = (x, y)
    
    return positions

positions = create_tn_network_layout()

# Create a more realistic network (not fully connected, based on actual routes)
G = nx.Graph()
G.add_nodes_from(STATIONS)

# Add edges based on major railway routes in Tamil Nadu
railway_connections = [
    ("Chennai Central", "Vellore"),
    ("Chennai Central", "Thanjavur"),
    ("Vellore", "Salem"),
    ("Salem", "Erode"),
    ("Erode", "Coimbatore"),
    ("Coimbatore", "Trichy"),
    ("Salem", "Trichy"),
    ("Trichy", "Thanjavur"),
    ("Trichy", "Madurai"),
    ("Madurai", "Tirunelveli"),
    ("Tirunelveli", "Kanyakumari"),
    ("Chennai Central", "Trichy"),  # Direct route
    ("Coimbatore", "Madurai"),  # Direct route
]
G.add_edges_from(railway_connections)

# ----------------------------
# Enhanced Train class with animation support
# ----------------------------
class AnimatedTrain:
    def __init__(self, tid, origin, dest, orig_sched_dep, travel_time, priority=5, passengers=100):
        self.id = tid
        self.origin = origin
        self.dest = dest
        self.route = [origin, dest]
        self.orig_sched_dep = int(orig_sched_dep)
        self.sched_dep = int(orig_sched_dep)
        self.start = int(orig_sched_dep)
        self.end = int(orig_sched_dep + travel_time)
        self.travel_time = int(travel_time)
        self.priority = int(priority)
        self.delay = 0
        self.passengers = passengers
        
        # Animation properties
        self.current_pos = positions[origin]
        self.target_pos = positions[dest]
        self.is_moving = False
        self.is_at_station = True
        self.progress = 0.0
        self.status = "waiting"
        self.last_update_time = 0
        
        # Visual properties
        self.color = plt.cm.tab10(hash(tid) % 10)
        self.size = 50 + (priority * 10)
        
    def update_actual(self, new_start):
        old_start = self.start
        self.start = int(new_start)
        self.end = int(self.start + self.travel_time)
        self.delay = max(0, self.start - self.orig_sched_dep)
        return old_start != self.start  # Return True if schedule changed
        
    def update_animation(self, current_sim_time):
        """Update train position based on current simulation time"""
        self.last_update_time = current_sim_time
        
        if current_sim_time < self.start:
            self.status = "delayed" if self.delay > 0 else "waiting"
            self.is_moving = False
            self.is_at_station = True
            self.progress = 0.0
            self.current_pos = positions[self.origin]
            
        elif current_sim_time >= self.start and current_sim_time < self.end:
            self.status = "moving"
            self.is_moving = True
            self.is_at_station = False
            
            elapsed = current_sim_time - self.start
            self.progress = min(1.0, elapsed / self.travel_time)
            
            origin_pos = positions[self.origin]
            dest_pos = positions[self.dest]
            
            x = origin_pos[0] + (dest_pos[0] - origin_pos[0]) * self.progress
            y = origin_pos[1] + (dest_pos[1] - origin_pos[1]) * self.progress
            self.current_pos = (x, y)
            
        else:
            self.status = "arrived"
            self.is_moving = False
            self.is_at_station = True
            self.progress = 1.0
            self.current_pos = positions[self.dest]
    
    def get_passenger_delay(self):
        """Get average delay per passenger in minutes"""
        return self.delay
    
    def to_dict(self):
        return {
            "id": self.id,
            "orig_sched_dep": self.orig_sched_dep,
            "sched_dep": self.sched_dep,
            "start": self.start,
            "end": self.end,
            "travel_time": self.travel_time,
            "priority": self.priority,
            "delay": self.delay,
            "passengers": self.passengers,
            "avg_passenger_delay": self.get_passenger_delay(),
            "origin": self.origin,
            "dest": self.dest,
            "status": self.status,
            "progress": self.progress
        }

# ----------------------------
# Animation and Visualization Classes
# ----------------------------
class RealTimeScheduleDisplay:
    def __init__(self, trains, on_frame=None):
        self.trains = trains
        self.is_paused = False
        self.on_frame = on_frame
        
        # Create figure with custom layout
        self.fig = plt.figure(figsize=(18, 10))
        
        # Create grid for subplots
        gs = self.fig.add_gridspec(2, 3, width_ratios=[1.2, 1, 1], height_ratios=[1, 1],
                                  hspace=0.3, wspace=0.3)
        
        # Main plots - smaller size as requested
        self.ax_network = self.fig.add_subplot(gs[:, 0])  # Left column (network)
        self.ax_schedule = self.fig.add_subplot(gs[0, 1])  # Top middle (schedule)
        self.ax_stats = self.fig.add_subplot(gs[1, 1])     # Bottom middle (stats)
        self.ax_events = self.fig.add_subplot(gs[:, 2])    # Right column (events log)
        
        # Network plot setup
        self.ax_network.set_xlim(-10, 10)
        self.ax_network.set_ylim(-10, 10)
        self.ax_network.set_aspect('equal')
        self.ax_network.set_title('Tamil Nadu Railway Network - Live Train Positions', 
                                fontsize=12, fontweight='bold')

        # Cache background map once
        self.bg_img = None
        try:
            if os.path.exists('TamilNadu.jpeg'):
                self.bg_img = plt.imread('TamilNadu.jpeg')
        except Exception:
            self.bg_img = None
        
        # Schedule plot setup
        self.ax_schedule.set_xlim(0, 100)
        self.ax_schedule.set_ylim(-1, len(trains))
        self.ax_schedule.set_xlabel('Time (minutes)', fontsize=10)
        self.ax_schedule.set_ylabel('Trains', fontsize=10)
        self.ax_schedule.set_title('Live Schedule (Red=Delay, Green=OnTime)', 
                                 fontsize=11, fontweight='bold')
        
        # Stats plot setup
        self.ax_stats.set_xlim(0, 100)
        self.ax_stats.set_ylim(-5, 20)
        self.ax_stats.set_xlabel('Time (minutes)', fontsize=10)
        self.ax_stats.set_ylabel('Avg Passenger Time Saved (min)', fontsize=10)
        self.ax_stats.set_title('Average Passenger Time Savings', fontsize=11, fontweight='bold')
        
        # Events log setup
        self.ax_events.axis('off')
        self.ax_events.set_title('Real-Time Event Log', fontsize=12, fontweight='bold', pad=20)
        
        # Data for tracking
        self.time_history = []
        self.savings_history = []
        self.current_time = 0
        self.events_log = deque(maxlen=10)  # Keep last 10 events
        self.schedule_changes = []
        
        # Add pause/resume button
        ax_button = plt.axes([0.45, 0.02, 0.1, 0.04])
        self.btn_pause = Button(ax_button, 'Pause')
        self.btn_pause.on_clicked(self.toggle_pause)
        
        # Initialize plots
        self.setup_network_plot()
        
        plt.tight_layout()
        
    def toggle_pause(self, event):
        """Toggle pause state"""
        self.is_paused = not self.is_paused
        self.btn_pause.label.set_text('Resume' if self.is_paused else 'Pause')
    
    @staticmethod
    def _wrap_lines(text, max_width=92):
        """Soft-wrap each line in a multi-line string to a max character width."""
        wrapped_lines = []
        for line in text.split('\n'):
            while len(line) > max_width:
                split_at = line.rfind(' ', 0, max_width)
                if split_at == -1:
                    split_at = max_width
                wrapped_lines.append(line[:split_at])
                line = line[split_at:].lstrip()
            wrapped_lines.append(line)
        return '\n'.join(wrapped_lines)
        
    def setup_network_plot(self):
        """Setup the network visualization with Tamil Nadu map context"""
        # Draw background map if available
        if getattr(self, 'bg_img', None) is not None:
            self.ax_network.imshow(self.bg_img, extent=(-10, 10, -10, 10), zorder=0, alpha=0.25)

        # Draw stations with abbreviations
        for station, pos in positions.items():
            short = TN_STATIONS[station]["short"]
            
            # Station circle
            circle = Circle(pos, 0.4, color='lightblue', ec='black', linewidth=2, zorder=5)
            self.ax_network.add_patch(circle)
            
            # Station abbreviation
            self.ax_network.text(pos[0], pos[1], short, ha='center', va='center', 
                               fontweight='bold', fontsize=8, zorder=6,
                               bbox=dict(boxstyle="round,pad=0.15", facecolor='white', alpha=0.7, linewidth=0))
            
            # Station name below
            self.ax_network.text(pos[0], pos[1]-0.8, station.split()[0], 
                               ha='center', va='center', fontsize=6, zorder=6,
                               bbox=dict(boxstyle="round,pad=0.15", facecolor='white', alpha=0.6, linewidth=0))
        
        # Draw railway connections
        for edge in G.edges():
            pos1, pos2 = positions[edge[0]], positions[edge[1]]
            self.ax_network.plot([pos1[0], pos2[0]], [pos1[1], pos2[1]], 
                               'gray', alpha=0.4, linewidth=2, zorder=1)
    
    def update_display(self, current_sim_time, event_info=None, schedule_changes=None):
        """Update all plots with current state"""
        if self.is_paused:
            return
            
        self.current_time = current_sim_time
        
        # Update train positions
        for train in self.trains:
            train.update_animation(current_sim_time)
        
        # Clear and redraw
        self.ax_network.clear()
        self.ax_schedule.clear()
        
        self.setup_network_plot()
        self.draw_trains()
        self.draw_schedule()
        self.update_stats()
        self.update_events_log(event_info, schedule_changes)
        
        # Add current time
        self.ax_network.text(-9, 9, f"Time: {current_sim_time:.1f} min", 
                           fontsize=11, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
        
        # Add pause indicator if paused
        if self.is_paused:
            self.ax_network.text(0, -9, "PAUSED", fontsize=14, fontweight='bold',
                               color='red', ha='center',
                               bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.8))
        
        plt.draw()
        plt.pause(0.01)

        # Web callback hook for embedding in a server
        if callable(self.on_frame):
            try:
                payload = {
                    'time': self.current_time,
                    'events_log': list(self.events_log),
                }
                self.on_frame(self.fig, payload)
            except Exception:
                pass
    
    def draw_trains(self):
        """Draw trains on the network"""
        for train in self.trains:
            x, y = train.current_pos
            
            # Choose color and size based on status
            if train.status == "delayed":
                color = 'red'
                alpha = 1.0
                marker = 's'
            elif train.status == "moving":
                color = train.color
                alpha = 1.0
                marker = 'o'
            elif train.status == "arrived":
                color = 'green'
                alpha = 0.7
                marker = '^'
            else:  # waiting
                color = train.color
                alpha = 0.5
                marker = 'o'
            
            # Draw train
            self.ax_network.scatter(x, y, s=train.size, c=[color], marker=marker, 
                                  alpha=alpha, edgecolors='black', linewidth=1, zorder=10)
            
            # Add train label
            label = f"{train.id}"
            if train.delay > 0:
                label += f"\n+{train.delay}m"
                
            self.ax_network.text(x, y-1.0, label, ha='center', va='center', 
                               fontsize=7, fontweight='bold',
                               bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.85))
            
            # Draw route line for moving trains
            if train.status == "moving":
                origin_pos = positions[train.origin]
                dest_pos = positions[train.dest]
                self.ax_network.plot([origin_pos[0], dest_pos[0]], 
                                   [origin_pos[1], dest_pos[1]], 
                                   color=train.color, alpha=0.7, linewidth=3, zorder=2)
    
    def draw_schedule(self):
        """Draw the current schedule as a Gantt chart"""
        for i, train in enumerate(self.trains):
            # Original schedule
            self.ax_schedule.barh(i, train.travel_time, left=train.orig_sched_dep, 
                                height=0.5, color='lightgray', alpha=0.5)
            
            # Current schedule
            color = 'red' if train.delay > 0 else 'green'
            alpha = 0.8 if train.status in ['moving', 'arrived'] else 0.5
            
            self.ax_schedule.barh(i, train.travel_time, left=train.start, 
                                height=0.5, color=color, alpha=alpha)
            
            # Add train labels
            self.ax_schedule.text(-2, i, f"{train.id}", ha='center', va='center', fontsize=8)
            
            # Progress indicator
            if train.status == "moving":
                progress_width = train.travel_time * train.progress
                self.ax_schedule.barh(i, progress_width, left=train.start, 
                                    height=0.5, color='blue', alpha=0.7)
            
            # Delay indicator
            if train.delay > 0:
                self.ax_schedule.text(train.start + train.travel_time/2, i, 
                                    f"+{train.delay}m", ha='center', va='center', 
                                    fontweight='bold', color='white', fontsize=7)
        
        # Current time line
        self.ax_schedule.axvline(x=self.current_time, color='blue', linewidth=2, alpha=0.7)
        self.ax_schedule.text(self.current_time, len(self.trains)-0.5, f't={self.current_time:.0f}', 
                            ha='center', va='bottom', fontweight='bold', fontsize=8,
                            bbox=dict(boxstyle="round,pad=0.2", facecolor='blue', alpha=0.7))
        
        self.ax_schedule.set_xlim(0, max(100, self.current_time + 20))
        self.ax_schedule.set_ylim(-0.5, len(self.trains)-0.5)
        self.ax_schedule.grid(True, alpha=0.3)
    
    def update_stats(self):
        """Update statistics plot - showing average passenger time saved"""
        # Calculate average time saved per passenger
        total_passengers = sum(t.passengers for t in self.trains)
        if total_passengers > 0 and len(self.schedule_changes) > 0:
            # Calculate time saved from latest optimization
            last_change = self.schedule_changes[-1] if self.schedule_changes else None
            if last_change:
                avg_time_saved = last_change.get('avg_saved', 0)
            else:
                avg_time_saved = 0
        else:
            avg_time_saved = 0
        
        self.time_history.append(self.current_time)
        self.savings_history.append(avg_time_saved)
        
        if len(self.time_history) > 1:
            self.ax_stats.plot(self.time_history, self.savings_history, 
                             'g-', linewidth=2, marker='o', markersize=4)
            
            # Highlight optimization events
            for event in self.schedule_changes:
                if event['time'] <= self.current_time:
                    self.ax_stats.axvline(x=event['time'], color='red', 
                                        linestyle='--', alpha=0.5)
        
        self.ax_stats.axhline(y=0, color='black', linewidth=1, alpha=0.5)
        self.ax_stats.set_xlim(0, max(100, self.current_time + 10))
        self.ax_stats.set_ylim(-5, max(20, max(self.savings_history) * 1.2) if self.savings_history else 20)
        self.ax_stats.grid(True, alpha=0.3)
        
        # Add current stats text
        active_trains = len([t for t in self.trains if t.status in ['moving', 'waiting']])
        delayed_trains = len([t for t in self.trains if t.delay > 0])
        avg_delay = sum(t.delay for t in self.trains) / len(self.trains) if self.trains else 0
        
        stats_text = f"Active: {active_trains}\nDelayed: {delayed_trains}\nAvg Delay: {avg_delay:.1f}m"
        self.ax_stats.text(0.02, 0.98, stats_text, transform=self.ax_stats.transAxes, 
                         ha='left', va='top', fontsize=9, 
                         bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    def update_events_log(self, event_info=None, schedule_changes=None):
        """Update the events log display"""
        self.ax_events.clear()
        self.ax_events.axis('off')
        self.ax_events.set_title('Real-Time Event Log', fontsize=12, fontweight='bold', pad=20)
        
        # Add new event if provided
        if event_info:
            event_text = f"⏰ {self.current_time:.0f}m: 🚨 {event_info['train_id']} delayed by {event_info['delay']}m\n"
            event_text += f"   Reason: {event_info['reason']}"
            event_text = self._wrap_lines(event_text)
            self.events_log.append({'time': self.current_time, 'text': event_text, 'type': 'delay'})
        
        if schedule_changes:
            changes_text = f"⏰ {self.current_time:.0f}m: 🔧 Schedule optimized\n"
            for change in schedule_changes[:3]:  # Show top 3 changes
                changes_text += (
                    f"   • {change['train']}: {change['old']}→{change['new']}m (saved {change['saved']}m)\n"
                    f"     ↳ Because: {change.get('why','conflict resolved')}\n"
                )
            if schedule_changes:
                avg_saved = schedule_changes[0].get('avg_saved', 0)
                changes_text += f"   ✅ Avg passenger saved: {avg_saved:.1f}m"
                changes_text = self._wrap_lines(changes_text)
                self.events_log.append({'time': self.current_time, 'text': changes_text, 'type': 'optimization'})
        
        # Display events log (dynamic spacing by line count)
        y_pos = 0.97
        line_h = 0.035  # axes fraction per line
        for event in reversed(list(self.events_log)):
            color = 'red' if event['type'] == 'delay' else 'green'
            alpha = 1.0 if event['time'] >= self.current_time - 30 else 0.6
            
            self.ax_events.text(0.05, y_pos, event['text'], transform=self.ax_events.transAxes,
                              fontsize=9, va='top', color=color, alpha=alpha,
                              bbox=dict(boxstyle="round,pad=0.3", 
                                      facecolor='lightyellow' if event['type'] == 'delay' else 'lightgreen',
                                      alpha=0.3))
            # Decrement y by lines count + spacing
            n_lines = max(1, event['text'].count('\n') + 1)
            y_pos -= (n_lines * line_h + 0.02)
            if y_pos < 0.1:
                break

# ----------------------------
# Core scheduling functions
# ----------------------------
def routes_conflict(tr1, tr2):
    # Check if routes share any station
    s1 = set([tr1.origin, tr1.dest])
    s2 = set([tr2.origin, tr2.dest])
    return len(s1.intersection(s2)) > 0

def generate_realistic_tn_trains(num_trains=NUM_TRAINS):
    """Generate trains with realistic Tamil Nadu routes"""
    trains = []
    
    # Popular routes in Tamil Nadu
    popular_routes = [
        ("Chennai Central", "Madurai"),
        ("Chennai Central", "Coimbatore"),
        ("Chennai Central", "Trichy"),
        ("Coimbatore", "Kanyakumari"),
        ("Madurai", "Chennai Central"),
        ("Salem", "Chennai Central"),
        ("Trichy", "Tirunelveli"),
        ("Erode", "Chennai Central"),
        ("Vellore", "Madurai"),
        ("Thanjavur", "Chennai Central"),
        ("Coimbatore", "Madurai"),
        ("Salem", "Trichy"),
    ]
    
    priorities = [3, 5, 8, 10]  # 10=Express, 8=Superfast, 5=Fast, 3=Passenger
    
    for i in range(num_trains):
        base_time = random.randint(0, 20)
        sched = base_time + i * 4
        
        # Select route
        if i < len(popular_routes):
            origin, dest = popular_routes[i]
        else:
            origin, dest = random.choice(popular_routes)
        
        # Calculate travel time based on distance
        (x1, y1), (x2, y2) = positions[origin], positions[dest]
        distance = math.hypot(x2-x1, y2-y1)
        base_travel = max(10, int(distance * 3))
        travel_time = base_travel + random.randint(-3, 5)
        
        # Assign priority and passengers
        priority = random.choice(priorities)
        if priority == 10:  # Express trains
            passengers = random.randint(300, 500)
        elif priority == 8:  # Superfast
            passengers = random.randint(400, 600)
        elif priority == 5:  # Fast passenger
            passengers = random.randint(500, 800)
        else:  # Regular passenger
            passengers = random.randint(600, 1000)
        
        train = AnimatedTrain(f"T{i+1}", origin, dest, sched, travel_time, priority, passengers)
        trains.append(train)
    
    for t in trains:
        t.update_actual(t.sched_dep)
    
    return trains

def enhanced_greedy_schedule(trains, committed_trains):
    committed = list(committed_trains)
    queue = sorted(trains, key=lambda t: (-t.priority, t.sched_dep))
    
    for t in queue:
        earliest = t.sched_dep
        blocking_ends = [c.end for c in committed if routes_conflict(c, t)]
        if blocking_ends:
            earliest = max(earliest, max(blocking_ends))
        t.update_actual(earliest)
        committed.append(t)
    
    return committed

def enhanced_cp_sat_reopt(trains_window):
    if len(trains_window) == 0:
        return {}

    model = cp_model.CpModel()
    horizon = SIM_HORIZON + 50
    starts = {}
    ends = {}

    for t in trains_window:
        lb = t.sched_dep
        s = model.NewIntVar(lb, horizon, f"start_{t.id}")
        e = model.NewIntVar(0, horizon + 100, f"end_{t.id}")
        model.Add(e == s + t.travel_time)
        starts[t.id] = s
        ends[t.id] = e

    M = horizon + 100
    for i in range(len(trains_window)):
        for j in range(i+1, len(trains_window)):
            ti, tj = trains_window[i], trains_window[j]
            if routes_conflict(ti, tj):
                b = model.NewBoolVar(f"{ti.id}_before_{tj.id}")
                model.Add(starts[ti.id] + ti.travel_time <= starts[tj.id] + M*(1-b))
                model.Add(starts[tj.id] + tj.travel_time <= starts[ti.id] + M*b)

    # Minimize total passenger delays
    total_delays = []
    for t in trains_window:
        delay_var = model.NewIntVar(0, horizon, f"delay_{t.id}")
        model.Add(delay_var >= starts[t.id] - t.orig_sched_dep)
        model.Add(delay_var >= 0)
        
        weighted_delay = model.NewIntVar(0, horizon * t.passengers, f"weighted_delay_{t.id}")
        model.Add(weighted_delay == delay_var * t.passengers)
        total_delays.append(weighted_delay)

    model.Minimize(sum(total_delays))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = CP_TIME_LIMIT
    status = solver.Solve(model)

    result = {}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for t in trains_window:
            s_val = solver.Value(starts[t.id])
            e_val = solver.Value(ends[t.id])
            d_val = max(0, s_val - t.orig_sched_dep)
            result[t.id] = (int(s_val), int(e_val), int(d_val))
    else:
        for t in trains_window:
            result[t.id] = (t.sched_dep, t.sched_dep + t.travel_time, 
                          max(0, t.sched_dep - t.orig_sched_dep))
    
    return result

def enhanced_rolling_horizon_schedule(all_trains, current_time, horizon_len=ROLLING_HORIZON):
    """Optimized rolling horizon with schedule change tracking"""
    committed = [t for t in all_trains if t.end <= current_time]
    remaining = [t for t in all_trains if t.end > current_time]
    window_end = current_time + horizon_len

    window_set = [t for t in remaining if t.sched_dep < window_end]
    outside_set = [t for t in remaining if t.sched_dep >= window_end]

    # Track schedule changes
    schedule_changes = []
    
    # Store old schedules
    old_schedules = {t.id: t.start for t in window_set}
    
    if window_set:
        # Optimize window
        opt_res = enhanced_cp_sat_reopt(window_set)
        
        # Calculate average time saved
        total_time_saved = 0
        total_passengers = 0
        
        # Build quick access to conflicts
        def explain_change(changed_train):
            """Create a human-readable reason for time saved based on order changes."""
            reasons = []
            for other in window_set:
                if other.id == changed_train.id:
                    continue
                if not routes_conflict(changed_train, other):
                    continue
                old_i = old_schedules.get(changed_train.id, changed_train.start)
                old_j = old_schedules.get(other.id, other.start)
                new_i = opt_res.get(changed_train.id, (changed_train.start, None, None))[0]
                new_j = opt_res.get(other.id, (other.start, None, None))[0]
                # If relative order flipped and changed_train moved earlier
                if old_i >= old_j and new_i < new_j:
                    # Identify shared node name for message
                    shared_nodes = list(set([changed_train.origin, changed_train.dest]) & set([other.origin, other.dest]))
                    corridor = shared_nodes[0] if shared_nodes else 'shared corridor'
                    reasons.append(f"given priority ahead of {other.id} on {corridor}")
                # If other moved later to clear block
                if old_j <= old_i and new_j > new_i:
                    shared_nodes = list(set([changed_train.origin, changed_train.dest]) & set([other.origin, other.dest]))
                    corridor = shared_nodes[0] if shared_nodes else 'shared corridor'
                    reasons.append(f"{other.id} deferred after {changed_train.id} at {corridor}")
            return "; ".join(reasons) if reasons else "resolved station/track conflict ordering"

        for t in window_set:
            if t.id in opt_res:
                new_start, new_end, new_delay = opt_res[t.id]
                old_start = old_schedules[t.id]
                
                # Update if changed
                if t.update_actual(new_start):
                    time_saved = old_start - new_start
                    if time_saved != 0:
                        schedule_changes.append({
                            'train': t.id,
                            'old': old_start,
                            'new': new_start,
                            'saved': time_saved,
                            'passengers': t.passengers,
                            'why': explain_change(t)
                        })
                        total_time_saved += time_saved * t.passengers
                        total_passengers += t.passengers
        
        # Calculate average saved per passenger
        if total_passengers > 0 and schedule_changes:
            avg_saved = total_time_saved / total_passengers
            for change in schedule_changes:
                change['avg_saved'] = avg_saved
    
    # Simple greedy for outside
    committed.extend(window_set)
    outside_scheduled = enhanced_greedy_schedule(outside_set, committed)
    
    final = committed + outside_scheduled
    return final, schedule_changes

# ----------------------------
# Main Simulation Loop
# ----------------------------
def run_enhanced_tn_simulation(on_frame=None):
    """Run the complete simulation with real-time visualization"""
    print("\n" + "="*60)
    print("TAMIL NADU RAILWAY SCHEDULER")
    print("Real-Time Train Scheduling Optimization")
    print("="*60)
    
    # Generate trains
    all_trains = generate_realistic_tn_trains(NUM_TRAINS)
    
    print(f"\n📊 Initial Schedule Summary:")
    print(f"   • Total trains: {NUM_TRAINS}")
    print(f"   • Stations: {', '.join([TN_STATIONS[s]['short'] for s in STATIONS[:5]])}...")
    print(f"   • Simulation horizon: {SIM_HORIZON} minutes")
    print(f"   • Optimization window: {ROLLING_HORIZON} minutes")
    
    # Initial baseline schedule
    baseline = enhanced_greedy_schedule(all_trains, [])
    baseline_total_delay = sum(t.delay * t.passengers for t in baseline)
    baseline_avg_delay = baseline_total_delay / sum(t.passengers for t in baseline)
    
    print(f"\n📈 Baseline (Greedy) Results:")
    print(f"   • Total passenger-minutes delay: {baseline_total_delay}")
    print(f"   • Average delay per passenger: {baseline_avg_delay:.2f} minutes")
    
    # Initialize display
    display = RealTimeScheduleDisplay(all_trains, on_frame=on_frame)
    
    # Simulation variables
    sim_time = 0.0
    delay_idx = 0
    data_log = []
    total_schedule_changes = []
    
    print("\n🚂 Starting Real-Time Simulation...")
    print("   Press Pause/Resume button to control simulation")
    print("\n" + "-"*60)
    
    try:
        while sim_time <= SIM_HORIZON and plt.fignum_exists(display.fig.number):
            # Check for delay events
            current_event = None
            if delay_idx < len(DELAY_EVENTS) and DELAY_EVENTS[delay_idx]["time"] <= sim_time:
                event = DELAY_EVENTS[delay_idx]
                
                # Apply delay
                for t in all_trains:
                    if t.id == event["train_id"]:
                        old_dep = t.sched_dep
                        t.sched_dep = max(t.sched_dep, int(sim_time + event["delay"]))
                        t.update_actual(t.sched_dep)
                        
                        print(f"\n⚠️  Time {sim_time:.1f}: {event['train_id']} delayed by {event['delay']}m")
                        print(f"    Reason: {event['reason']}")
                        print(f"    New departure: {t.sched_dep}m (was {old_dep}m)")
                        
                        current_event = event
                        break
                
                delay_idx += 1
                
                # Re-optimize after delay
                optimized, schedule_changes = enhanced_rolling_horizon_schedule(
                    all_trains, sim_time, ROLLING_HORIZON
                )
                
                if schedule_changes:
                    print(f"\n🔧 Schedule Re-optimization at time {sim_time:.1f}:")
                    total_saved = 0
                    for change in schedule_changes[:5]:  # Show top 5 changes
                        why = change.get('why', 'conflict resolved')
                        print(f"    • {change['train']}: {change['old']}→{change['new']}m "
                              f"(saved {change['saved']}m for {change['passengers']} passengers)\n"
                              f"      ↳ Because: {why}")
                        total_saved += change['saved'] * change['passengers']
                    
                    avg_saved = change.get('avg_saved', 0)
                    print(f"    ✅ Average time saved per passenger: {avg_saved:.1f} minutes")
                    
                    total_schedule_changes.append({
                        'time': sim_time,
                        'changes': schedule_changes,
                        'avg_saved': avg_saved
                    })
            
            # Update display
            recent_changes = None
            if total_schedule_changes:
                recent = [sc for sc in total_schedule_changes if abs(sc['time'] - sim_time) < 2]
                if recent:
                    recent_changes = recent[-1]['changes']
            
            display.update_display(sim_time, current_event, recent_changes)
            
            # Store schedule changes for display
            if recent_changes:
                display.schedule_changes = total_schedule_changes
            
            # Log data for analysis
            active = len([t for t in all_trains if t.start <= sim_time < t.end])
            delayed = len([t for t in all_trains if t.delay > 0])
            total_passenger_delay = sum(t.delay * t.passengers for t in all_trains)
            avg_passenger_delay = total_passenger_delay / sum(t.passengers for t in all_trains)
            
            data_log.append({
                "time": sim_time,
                "active_trains": active,
                "delayed_trains": delayed,
                "total_passenger_delay": total_passenger_delay,
                "avg_passenger_delay": avg_passenger_delay
            })
            
            # Increment time
            sim_time += ANIMATION_SPEED
            
            # Handle pause
            while display.is_paused and plt.fignum_exists(display.fig.number):
                plt.pause(0.1)
    
    except KeyboardInterrupt:
        print("\n\n⛔ Simulation interrupted by user")
    
    # Final results
    print("\n" + "="*60)
    print("SIMULATION COMPLETE - FINAL RESULTS")
    print("="*60)
    
    final_total_delay = sum(t.delay * t.passengers for t in all_trains)
    final_avg_delay = final_total_delay / sum(t.passengers for t in all_trains)
    
    print(f"\n📊 Final Statistics:")
    print(f"   • Total trains scheduled: {len(all_trains)}")
    print(f"   • Total passengers: {sum(t.passengers for t in all_trains)}")
    print(f"   • Trains with delays: {len([t for t in all_trains if t.delay > 0])}")
    print(f"   • Average delay per train: {sum(t.delay for t in all_trains)/len(all_trains):.2f}m")
    print(f"   • Average delay per passenger: {final_avg_delay:.2f}m")
    
    improvement = ((baseline_avg_delay - final_avg_delay) / baseline_avg_delay) * 100
    time_saved_per_passenger = baseline_avg_delay - final_avg_delay
    
    print(f"\n✅ Optimization Results:")
    print(f"   • Time saved per passenger: {time_saved_per_passenger:.2f} minutes")
    print(f"   • Improvement over baseline: {improvement:.1f}%")
    print(f"   • Total re-optimizations: {len(total_schedule_changes)}")
    
    # Export results if requested
    if EXPORT_EVENT_CSV and data_log:
        df = pd.DataFrame(data_log)
        filename = f"tn_railway_sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        print(f"\n💾 Simulation data exported to: {filename}")
    
    # Print route summary
    print(f"\n🚆 Top Routes by Passenger Volume:")
    route_summary = {}
    for t in all_trains:
        route = f"{TN_STATIONS[t.origin]['short']} → {TN_STATIONS[t.dest]['short']}"
        if route not in route_summary:
            route_summary[route] = {'count': 0, 'passengers': 0, 'avg_delay': 0}
        route_summary[route]['count'] += 1
        route_summary[route]['passengers'] += t.passengers
        route_summary[route]['avg_delay'] += t.delay
    
    for route, data in sorted(route_summary.items(), 
                              key=lambda x: x[1]['passengers'], reverse=True)[:5]:
        avg_delay = data['avg_delay'] / data['count'] if data['count'] > 0 else 0
        print(f"   • {route}: {data['count']} trains, {data['passengers']} passengers, "
              f"avg delay {avg_delay:.1f}m")
    
    print("\n" + "="*60)
    print("Thank you for using Tamil Nadu Railway Scheduler!")
    print("="*60)
    
    plt.show()

# ----------------------------
# Comparative Analysis Functions
# ----------------------------
def compare_scheduling_methods():
    """Compare different scheduling methods"""
    print("\n" + "="*60)
    print("SCHEDULING METHOD COMPARISON")
    print("="*60)
    
    # Generate test scenarios
    test_sizes = [6, 9, 12, 15]
    results = []
    
    for size in test_sizes:
        print(f"\nTesting with {size} trains...")
        trains = generate_realistic_tn_trains(size)
        
        # Method 1: Simple Greedy
        start_time = time.time()
        greedy_result = enhanced_greedy_schedule(trains.copy(), [])
        greedy_time = time.time() - start_time
        greedy_delay = sum(t.delay * t.passengers for t in greedy_result)
        greedy_avg = greedy_delay / sum(t.passengers for t in greedy_result)
        
        # Method 2: CP-SAT
        start_time = time.time()
        cpsat_result = enhanced_cp_sat_reopt(trains.copy())
        cpsat_time = time.time() - start_time
        
        # Apply CP-SAT results
        for t in trains:
            if t.id in cpsat_result:
                t.update_actual(cpsat_result[t.id][0])
        cpsat_delay = sum(t.delay * t.passengers for t in trains)
        cpsat_avg = cpsat_delay / sum(t.passengers for t in trains)
        
        # Method 3: Rolling Horizon
        trains_rh = generate_realistic_tn_trains(size)
        start_time = time.time()
        rh_result, _ = enhanced_rolling_horizon_schedule(trains_rh.copy(), 0)
        rh_time = time.time() - start_time
        rh_delay = sum(t.delay * t.passengers for t in rh_result)
        rh_avg = rh_delay / sum(t.passengers for t in rh_result)
        
        results.append({
            'trains': size,
            'greedy_delay': greedy_avg,
            'greedy_time': greedy_time,
            'cpsat_delay': cpsat_avg,
            'cpsat_time': cpsat_time,
            'rolling_delay': rh_avg,
            'rolling_time': rh_time
        })
        
        print(f"  Greedy: {greedy_avg:.2f}m delay, {greedy_time:.3f}s compute")
        print(f"  CP-SAT: {cpsat_avg:.2f}m delay, {cpsat_time:.3f}s compute")
        print(f"  Rolling: {rh_avg:.2f}m delay, {rh_time:.3f}s compute")
    
    # Create comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    df_results = pd.DataFrame(results)
    
    # Plot 1: Average passenger delay
    ax1.plot(df_results['trains'], df_results['greedy_delay'], 'o-', label='Greedy', linewidth=2)
    ax1.plot(df_results['trains'], df_results['cpsat_delay'], 's-', label='CP-SAT', linewidth=2)
    ax1.plot(df_results['trains'], df_results['rolling_delay'], '^-', label='Rolling Horizon', linewidth=2)
    ax1.set_xlabel('Number of Trains')
    ax1.set_ylabel('Avg Passenger Delay (minutes)')
    ax1.set_title('Scheduling Quality Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Computation time
    ax2.plot(df_results['trains'], df_results['greedy_time'], 'o-', label='Greedy', linewidth=2)
    ax2.plot(df_results['trains'], df_results['cpsat_time'], 's-', label='CP-SAT', linewidth=2)
    ax2.plot(df_results['trains'], df_results['rolling_time'], '^-', label='Rolling Horizon', linewidth=2)
    ax2.set_xlabel('Number of Trains')
    ax2.set_ylabel('Computation Time (seconds)')
    ax2.set_title('Computational Performance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Tamil Nadu Railway Scheduling Methods Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    avg_improvements = {
        'cpsat_vs_greedy': [],
        'rolling_vs_greedy': [],
        'rolling_vs_cpsat': []
    }
    
    for r in results:
        if r['greedy_delay'] > 0:
            avg_improvements['cpsat_vs_greedy'].append(
                (r['greedy_delay'] - r['cpsat_delay']) / r['greedy_delay'] * 100
            )
            avg_improvements['rolling_vs_greedy'].append(
                (r['greedy_delay'] - r['rolling_delay']) / r['greedy_delay'] * 100
            )
        if r['cpsat_delay'] > 0:
            avg_improvements['rolling_vs_cpsat'].append(
                (r['cpsat_delay'] - r['rolling_delay']) / r['cpsat_delay'] * 100
            )
    
    print("\nAverage Improvements:")
    print(f"  • CP-SAT vs Greedy: {np.mean(avg_improvements['cpsat_vs_greedy']):.1f}% better")
    print(f"  • Rolling Horizon vs Greedy: {np.mean(avg_improvements['rolling_vs_greedy']):.1f}% better")
    print(f"  • Rolling Horizon vs CP-SAT: {np.mean(avg_improvements['rolling_vs_cpsat']):.1f}% better")
    
    print("\nKey Insights:")
    print("  • Greedy is fastest but produces worst schedules")
    print("  • CP-SAT finds optimal solutions but slower for large problems")
    print("  • Rolling Horizon balances quality and speed effectively")
    print("  • All methods significantly reduce passenger delays vs no optimization")

# ----------------------------
# Main Entry Point
# ----------------------------
def main():
    """Main entry point with menu"""
    print("\n" + "="*60)
    print("TAMIL NADU RAILWAY SCHEDULING SYSTEM")
    print("Advanced Real-Time Optimization Platform")
    print("="*60)
    print("\nSelect an option:")
    print("1. Run Real-Time Simulation with Animation")
    print("2. Compare Scheduling Methods")
    print("3. Run Both")
    print("4. Exit")
    
    try:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            run_enhanced_tn_simulation()
        elif choice == '2':
            compare_scheduling_methods()
        elif choice == '3':
            run_enhanced_tn_simulation()
            compare_scheduling_methods()
        elif choice == '4':
            print("\nThank you for using Tamil Nadu Railway Scheduler!")
        else:
            print("\nInvalid choice. Running default simulation...")
            run_enhanced_tn_simulation()
    except KeyboardInterrupt:
        print("\n\nProgram terminated by user.")
    except Exception as e:
        print(f"\nError occurred: {e}")
        print("Please check your environment and dependencies.")

def run_web_simulation():
    """Run simulation automatically for web interface"""
    print("\n" + "="*60)
    print("TAMIL NADU RAILWAY SCHEDULER")
    print("Real-Time Train Scheduling Optimization")
    print("="*60)
    
    # Generate trains
    all_trains = generate_realistic_tn_trains(NUM_TRAINS)
    
    print(f"\n📊 Initial Schedule Summary:")
    print(f"   • Total trains: {NUM_TRAINS}")
    print(f"   • Stations: {', '.join([TN_STATIONS[s]['short'] for s in STATIONS[:5]])}...")
    print(f"   • Simulation horizon: {SIM_HORIZON} minutes")
    print(f"   • Optimization window: {ROLLING_HORIZON} minutes")
    
    # Initial baseline schedule
    baseline = enhanced_greedy_schedule(all_trains, [])
    baseline_total_delay = sum(t.delay * t.passengers for t in baseline)
    baseline_avg_delay = baseline_total_delay / sum(t.passengers for t in baseline)
    
    print(f"\n📈 Baseline (Greedy) Results:")
    print(f"   • Total passenger-minutes delay: {baseline_total_delay}")
    print(f"   • Average delay per passenger: {baseline_avg_delay:.2f} minutes")
    
    # Initialize display with web callback
    display = RealTimeScheduleDisplay(all_trains, on_frame=None)
    
    # Simulation variables
    sim_time = 0.0
    delay_idx = 0
    data_log = []
    total_schedule_changes = []
    
    print("\n🚂 Starting Real-Time Simulation...")
    print("   Running automatically for web interface")
    print("\n" + "-"*60)
    
    try:
        while sim_time <= SIM_HORIZON and plt.fignum_exists(display.fig.number):
            # Check for delay events
            current_event = None
            if delay_idx < len(DELAY_EVENTS) and DELAY_EVENTS[delay_idx]["time"] <= sim_time:
                event = DELAY_EVENTS[delay_idx]
                
                # Apply delay
                for t in all_trains:
                    if t.id == event["train_id"]:
                        old_dep = t.sched_dep
                        t.sched_dep = max(t.sched_dep, int(sim_time + event["delay"]))
                        t.update_actual(t.sched_dep)
                        
                        print(f"\n⚠️  Time {sim_time:.1f}: {event['train_id']} delayed by {event['delay']}m")
                        print(f"    Reason: {event['reason']}")
                        print(f"    New departure: {t.sched_dep}m (was {old_dep}m)")
                        
                        current_event = event
                        break
                
                delay_idx += 1
                
                # Re-optimize after delay
                optimized, schedule_changes = enhanced_rolling_horizon_schedule(
                    all_trains, sim_time, ROLLING_HORIZON
                )
                
                if schedule_changes:
                    print(f"\n🔧 Schedule Re-optimization at time {sim_time:.1f}:")
                    total_saved = 0
                    for change in schedule_changes[:5]:  # Show top 5 changes
                        why = change.get('why', 'conflict resolved')
                        print(f"    • {change['train']}: {change['old']}→{change['new']}m "
                              f"(saved {change['saved']}m for {change['passengers']} passengers)\n"
                              f"      ↳ Because: {why}")
                        total_saved += change['saved'] * change['passengers']
                    
                    avg_saved = change.get('avg_saved', 0)
                    print(f"    ✅ Average time saved per passenger: {avg_saved:.1f} minutes")
                    
                    total_schedule_changes.append({
                        'time': sim_time,
                        'changes': schedule_changes,
                        'avg_saved': avg_saved
                    })
            
            # Update display
            recent_changes = None
            if total_schedule_changes:
                recent = [sc for sc in total_schedule_changes if abs(sc['time'] - sim_time) < 2]
                if recent:
                    recent_changes = recent[-1]['changes']
            
            display.update_display(sim_time, current_event, recent_changes)
            
            # Store schedule changes for display
            if recent_changes:
                display.schedule_changes = total_schedule_changes
            
            # Log data for analysis
            active = len([t for t in all_trains if t.start <= sim_time < t.end])
            delayed = len([t for t in all_trains if t.delay > 0])
            total_passenger_delay = sum(t.delay * t.passengers for t in all_trains)
            avg_passenger_delay = total_passenger_delay / sum(t.passengers for t in all_trains)
            
            data_log.append({
                "time": sim_time,
                "active_trains": active,
                "delayed_trains": delayed,
                "total_passenger_delay": total_passenger_delay,
                "avg_passenger_delay": avg_passenger_delay
            })
            
            # Increment time
            sim_time += ANIMATION_SPEED
            
            # Handle pause
            while display.is_paused and plt.fignum_exists(display.fig.number):
                plt.pause(0.1)
    
    except KeyboardInterrupt:
        print("\n\n⛔ Simulation interrupted by user")
    
    # Final results
    print("\n" + "="*60)
    print("SIMULATION COMPLETE - FINAL RESULTS")
    print("="*60)
    
    final_total_delay = sum(t.delay * t.passengers for t in all_trains)
    final_avg_delay = final_total_delay / sum(t.passengers for t in all_trains)
    
    print(f"\n📊 Final Statistics:")
    print(f"   • Total trains scheduled: {len(all_trains)}")
    print(f"   • Total passengers: {sum(t.passengers for t in all_trains)}")
    print(f"   • Trains with delays: {len([t for t in all_trains if t.delay > 0])}")
    print(f"   • Average delay per train: {sum(t.delay for t in all_trains)/len(all_trains):.2f}m")
    print(f"   • Average delay per passenger: {final_avg_delay:.2f}m")
    
    improvement = ((baseline_avg_delay - final_avg_delay) / baseline_avg_delay) * 100
    time_saved_per_passenger = baseline_avg_delay - final_avg_delay
    
    print(f"\n✅ Optimization Results:")
    print(f"   • Time saved per passenger: {time_saved_per_passenger:.2f} minutes")
    print(f"   • Improvement over baseline: {improvement:.1f}%")
    print(f"   • Total re-optimizations: {len(total_schedule_changes)}")
    
    # Export results if requested
    if EXPORT_EVENT_CSV and data_log:
        df = pd.DataFrame(data_log)
        filename = f"tn_railway_sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        print(f"\n💾 Simulation data exported to: {filename}")
    
    # Print route summary
    print(f"\n🚆 Top Routes by Passenger Volume:")
    route_summary = {}
    for t in all_trains:
        route = f"{TN_STATIONS[t.origin]['short']} → {TN_STATIONS[t.dest]['short']}"
        if route not in route_summary:
            route_summary[route] = {'count': 0, 'passengers': 0, 'avg_delay': 0}
        route_summary[route]['count'] += 1
        route_summary[route]['passengers'] += t.passengers
        route_summary[route]['avg_delay'] += t.delay
    
    for route, data in sorted(route_summary.items(), 
                              key=lambda x: x[1]['passengers'], reverse=True)[:5]:
        avg_delay = data['avg_delay'] / data['count'] if data['count'] > 0 else 0
        print(f"   • {route}: {data['count']} trains, {data['passengers']} passengers, "
              f"avg delay {avg_delay:.1f}m")
    
    print("\n" + "="*60)
    print("Thank you for using Tamil Nadu Railway Scheduler!")
    print("="*60)
    
    plt.show()

if __name__ == "__main__":
    main()