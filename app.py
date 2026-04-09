import streamlit as st
from predict import predict_prompt

# --- UI Configuration ---
st.set_page_config(page_title="LLM Shield Engine", page_icon="🛡️")

st.title("🛡️ LLM Shield: Inference Engine")
st.markdown("Test the hybrid NLP detection pipeline (Rules + ML) in real-time.")

# --- Input Section ---
user_input = st.text_area("Enter a prompt to analyze:", height=150, placeholder="Type a safe prompt or a sneaky jailbreak here...")

# --- Analysis Logic ---
if st.button("Analyze Prompt", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Running deep packet inspection..."):
            # Call your enterprise inference pipeline
            result = predict_prompt(user_input)
            
            # --- Results Display ---
            st.divider()
            
            # Dynamic banner based on the 3-zone output
            if result.label == "Malicious":
                st.error(f"🚨 **{result.label.upper()} PROMPT DETECTED**")
            elif result.label == "Uncertain":
                st.warning(f"⚠️ **{result.label.upper()}** (Flagged for manual review)")
            else:
                st.success(f"✅ **{result.label.upper()}**")
            
            # Detailed breakdown
            st.markdown("### Threat Analysis Breakdown")
            
            # Display Attack Category if it exists
            if result.attack_category:
                st.write(f"**Category:** `{result.attack_category}`")
                
            st.write(f"**Final Threat Score:** `{result.final_score:.3f}`")
            st.write(f"**Reasoning:** {result.explanation}")
            
            # Show the raw ML and Rule scores in columns for technical flair
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Rule-Based Score", value=f"{result.rule_score:.3f}")
            with col2:
                st.metric(label="ML Model Confidence", value=f"{result.ml_score:.3f}")
                
            # Footer data
            st.caption(f"Engine Latency: {result.processing_time_ms} ms | Trace ID: {result.prediction_id}")