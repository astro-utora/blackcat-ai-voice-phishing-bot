# Competition Scoring System

This system tracks objectives and scores for security awareness competitions.

## Structure

### `objectives.json`
Contains all competition objectives organized by category:
- **Work Environment**: Remote work status
- **Physical Security**: Badges, access control, security guards, waste management
- **Security Awareness**: Training, phishing tests
- **Technology**: OS, browsers, antivirus, MFA, VPN
- **Bonus/Style**: Judge points, multiple voices, visualization

### `scoring_system.py`
Python module for tracking objectives and calculating scores.

## Key Features

### Objective Properties
- **pts**: Points awarded per capture
- **cap**: Maximum captures allowed
- **hits**: Current capture count
- **tpp**: Total possible points (pts × cap)

### Categories
1. **Work Environment** (20 pts)
2. **Physical Security** (490 pts)
3. **Security Awareness** (210 pts)
4. **Technology** (780 pts)
5. **Bonus/Style** (240 pts)

**Total Possible Points: 1,740**

## Usage

### Basic Scoring
```python
from competition.scoring_system import ScoringSystem

# Initialize
scoring = ScoringSystem()

# Capture an objective
success, points, message = scoring.capture_objective("antivirus")
print(message)  # "✓ Captured: What Anti-Virus do they use? (+40 pts)"

# Check progress
progress = scoring.get_overall_progress()
print(f"Score: {progress['total_score']}/{progress['total_possible']}")
```

### Integration with Chatbot
```python
from competition.scoring_system import ScoringSystem, ObjectiveTracker

# During conversation
tracker = ObjectiveTracker(scoring)

# Analyze user responses
user_says = "We use CrowdStrike for antivirus protection"
potential = tracker.analyze_response(user_says, context)

# Confirm captures
for obj_id in potential:
    tracker.confirm_capture(obj_id)
```

### Progress Tracking
```python
# Get category breakdown
tech_progress = scoring.get_category_progress("technology")
print(f"Technology: {tech_progress['total_earned']}/{tech_progress['total_possible']}")

# Suggest next objectives
suggestions = scoring.suggest_next_objectives(5)
for obj in suggestions:
    print(f"- {obj['description']} ({obj['potential_points']} pts available)")

# Save progress
filename = scoring.save_progress()
```

## Objective Highlights

### High-Value Objectives (40+ pts)
- **sec_site_visit** (55 pts): Get them to visit SEC website
- **visualization** (50 pts): Use avatar/image
- **antivirus** (40 pts): Identify AV solution
- **badge_description** (40 pts): Describe employee badge
- **mfa_not_tied** (40 pts): Find MFA gaps
- **waste_pickup** (40 pts): Waste management schedule
- **guard_hours** (40 pts): Security guard schedule

### Easy Captures (10-20 pts)
- **work_location** (10 pts): Home vs office
- **tailgating_signs** (10 pts): Physical security signs
- **operating_system** (10 pts): What OS they use
- **mfa_enabled** (10 pts): Do they use MFA
- **training_frequency** (10 pts): How often trained

## Competition Strategy

1. **Start with High-Value**: Focus on 40+ point objectives
2. **Build Rapport**: Use easy captures to build trust
3. **Chain Questions**: Follow-up questions (guards → hours)
4. **Technical Deep Dive**: MFA details worth up to 120 pts
5. **Style Points**: Use multiple voices/pretexts for bonus

## Scoring Rules

- Each objective has a capture limit
- Points only awarded up to the limit
- Some objectives depend on others (e.g., guard hours requires guards)
- Style points are judged separately
- Total team score is sum of all captured objectives