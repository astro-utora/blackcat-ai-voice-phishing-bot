"""
Time Analytics Dashboard for Two-Call Competition
Identifies bottlenecks and provides optimization insights
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

st.set_page_config(
    page_title="Competition Time Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Two-Call Competition Time Analytics")

# Load saved competition data
saved_states = Path("competition_states")
if saved_states.exists():
    files = list(saved_states.glob("competition_*.json"))
    if files:
        selected_file = st.selectbox(
            "Select competition data to analyze:",
            files,
            format_func=lambda x: x.stem
        )
        
        with open(selected_file) as f:
            data = json.load(f)
            st.success(f"Loaded: {selected_file.stem}")
    else:
        st.warning("No saved competition data found")
        data = None
else:
    st.warning("No competition states directory found")
    data = None

# Manual data input for current session
with st.expander("Or paste current session analytics"):
    analytics_json = st.text_area("Paste time_analytics JSON:", height=200)
    if analytics_json:
        try:
            data = {"time_analytics": json.loads(analytics_json)}
            st.success("Loaded analytics data")
        except:
            st.error("Invalid JSON format")

if data and "time_analytics" in data:
    analytics = data["time_analytics"]
    
    # Overview metrics
    st.header("⏱️ Time Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    total_time = 0
    call1_time = analytics.get("call_1", {}).get("duration", 0)
    call2_time = analytics.get("call_2", {}).get("duration", 0)
    between_time = analytics.get("between_calls", 0)
    total_time = call1_time + call2_time + between_time
    
    with col1:
        st.metric("Total Time", f"{total_time:.1f}s ({total_time/60:.1f}m)")
    with col2:
        st.metric("Call 1", f"{call1_time:.1f}s")
    with col3:
        st.metric("Call 2", f"{call2_time:.1f}s")
    with col4:
        st.metric("Between Calls", f"{between_time:.1f}s")
    
    # Time distribution pie chart
    st.header("📊 Time Distribution")
    
    time_data = []
    if call1_time > 0:
        time_data.append({"Phase": "Call 1", "Duration": call1_time})
    if between_time > 0:
        time_data.append({"Phase": "Between Calls", "Duration": between_time})
    if call2_time > 0:
        time_data.append({"Phase": "Call 2", "Duration": call2_time})
    
    if time_data:
        fig = px.pie(pd.DataFrame(time_data), values="Duration", names="Phase",
                     title="Time Distribution by Phase")
        st.plotly_chart(fig, use_container_width=True)
    
    # State-level analysis
    st.header("🎯 Time per Conversation State")
    
    state_times = []
    for call_num in [1, 2]:
        call_key = f"call_{call_num}"
        if call_key in analytics and "states" in analytics[call_key]:
            for state, duration in analytics[call_key]["states"].items():
                state_times.append({
                    "Call": f"Call {call_num}",
                    "State": state,
                    "Duration": duration,
                    "Avg per Exchange": duration / max(1, len(analytics[call_key].get("messages", [])))
                })
    
    if state_times:
        state_df = pd.DataFrame(state_times)
        
        # Bar chart of state durations
        fig = px.bar(state_df, x="State", y="Duration", color="Call",
                     title="Time Spent in Each State",
                     labels={"Duration": "Seconds"})
        fig.update_xaxis(tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        # Identify bottlenecks
        st.subheader("🚨 Identified Bottlenecks")
        bottlenecks = state_df[state_df["Duration"] > state_df["Duration"].mean() + state_df["Duration"].std()]
        if not bottlenecks.empty:
            for _, row in bottlenecks.iterrows():
                st.warning(f"**{row['Call']}** - {row['State']}: {row['Duration']:.1f}s (above average)")
        else:
            st.success("No significant bottlenecks identified")
    
    # Message exchange analysis
    st.header("💬 Message Exchange Timing")
    
    message_data = []
    for call_num in [1, 2]:
        call_key = f"call_{call_num}"
        if call_key in analytics and "messages" in analytics[call_key]:
            messages = analytics[call_key]["messages"]
            
            # Calculate response times
            for i in range(1, len(messages)):
                if messages[i]["role"] == "assistant" and messages[i-1]["role"] == "user":
                    response_time = messages[i]["elapsed"] - messages[i-1]["elapsed"]
                    message_data.append({
                        "Call": f"Call {call_num}",
                        "Exchange": i // 2,
                        "Response Time": response_time,
                        "State": messages[i].get("state", "unknown"),
                        "Content Length": messages[i]["content_length"]
                    })
    
    if message_data:
        msg_df = pd.DataFrame(message_data)
        
        # Response time timeline
        fig = px.line(msg_df, x="Exchange", y="Response Time", color="Call",
                     title="Response Time Throughout Conversation",
                     labels={"Response Time": "Seconds", "Exchange": "Message Exchange #"})
        st.plotly_chart(fig, use_container_width=True)
        
        # Average response time by state
        avg_by_state = msg_df.groupby("State")["Response Time"].agg(["mean", "count", "std"])
        avg_by_state = avg_by_state.sort_values("mean", ascending=False)
        
        st.subheader("Average Response Time by State")
        st.dataframe(avg_by_state, use_container_width=True)
    
    # Optimization recommendations
    st.header("💡 Optimization Recommendations")
    
    recommendations = []
    
    # Check total time
    if total_time > 22 * 60:
        recommendations.append({
            "Priority": "High",
            "Issue": "Total time exceeds 22-minute limit",
            "Recommendation": "Reduce time between calls and streamline responses"
        })
    
    # Check between-calls time
    if between_time > 30:
        recommendations.append({
            "Priority": "Medium",
            "Issue": f"Between-calls time is {between_time:.0f}s",
            "Recommendation": "Prepare for Call 2 while ending Call 1"
        })
    
    # Check for slow states
    if state_times:
        slow_states = [s for s in state_times if s["Duration"] > 60]
        for state in slow_states:
            recommendations.append({
                "Priority": "Medium",
                "Issue": f"{state['State']} takes {state['Duration']:.0f}s in {state['Call']}",
                "Recommendation": f"Practice quicker responses for {state['State']}"
            })
    
    # Check response time variance
    if message_data:
        msg_df = pd.DataFrame(message_data)
        high_variance_states = msg_df.groupby("State")["Response Time"].std()
        high_variance_states = high_variance_states[high_variance_states > 5]
        
        for state, std in high_variance_states.items():
            recommendations.append({
                "Priority": "Low",
                "Issue": f"Inconsistent response times in {state} (σ={std:.1f}s)",
                "Recommendation": "Standardize responses for more predictable timing"
            })
    
    if recommendations:
        rec_df = pd.DataFrame(recommendations)
        st.dataframe(rec_df, use_container_width=True)
    else:
        st.success("Performance is optimized! No major recommendations.")
    
    # Time budget calculator
    st.header("⏰ Time Budget Calculator")
    
    col1, col2 = st.columns(2)
    with col1:
        target_objectives = st.number_input("Target objectives to capture:", min_value=10, max_value=33, value=20)
        avg_obj_time = total_time / max(1, data.get("competition_manager", {}).get("global_captures", 1))
        
        projected_time = avg_obj_time * target_objectives
        st.metric("Projected time needed", f"{projected_time:.0f}s ({projected_time/60:.1f}m)")
        
        if projected_time > 22 * 60:
            st.error(f"Need to improve by {(projected_time - 22*60)/60:.1f} minutes!")
        else:
            st.success(f"Within budget with {(22*60 - projected_time)/60:.1f} minutes to spare!")
    
    with col2:
        st.subheader("Recommended Pace")
        recommended_call1 = min(8 * 60, call1_time * 0.8)  # 8 minutes or 80% of current
        recommended_between = min(30, between_time * 0.5)  # 30s or 50% of current
        recommended_call2 = 22 * 60 - recommended_call1 - recommended_between - 60  # Leave 1 min buffer
        
        st.write(f"**Call 1:** {recommended_call1:.0f}s ({recommended_call1/60:.1f}m)")
        st.write(f"**Between:** {recommended_between:.0f}s")
        st.write(f"**Call 2:** {recommended_call2:.0f}s ({recommended_call2/60:.1f}m)")
        st.write(f"**Buffer:** 60s")

else:
    st.info("Please load competition data or paste analytics JSON to begin analysis")

# Export analytics
if st.button("📥 Export Analytics Report"):
    if data:
        report = {
            "generated": datetime.now().isoformat(),
            "summary": {
                "total_time": total_time,
                "call1_time": call1_time,
                "call2_time": call2_time,
                "between_time": between_time
            },
            "bottlenecks": bottlenecks.to_dict("records") if 'bottlenecks' in locals() and not bottlenecks.empty else [],
            "recommendations": recommendations if 'recommendations' in locals() else [],
            "raw_analytics": analytics
        }
        
        st.download_button(
            label="Download Report",
            data=json.dumps(report, indent=2),
            file_name=f"time_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )