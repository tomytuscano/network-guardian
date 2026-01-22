import joblib
import logging
from datetime import datetime
from nfstream import NFStreamer, NFPlugin

# 1. Setup Logging
logging.basicConfig(
    filename='network_detections.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class NetworkGuardian(NFPlugin):
    def on_init(self, packet, flow):
        flow.udps.prediction = None
        flow.udps.confidence = 0.0

    def on_expire(self, flow):
        try:
            # 2. Extract features dynamically (same as training)
            feature_vector = []
            for name in self.user_data['feature_names']:
                feature_vector.append(getattr(flow, name))

            # 3. Predict Probability
            model = self.user_data['model']
            probs = model.predict_proba([feature_vector])[0]
            max_prob = max(probs)
            prediction_id = probs.argmax()

            # 4. Filter by Confidence (90% threshold)
            if max_prob >= 0.90:
                label = self.user_data['labels'].get(prediction_id, "Unknown")
                
                # We only log if it's NOT "Normal" traffic
                if label != "Normal":
                    log_msg = (f"DETECTED: {label} | Confidence: {max_prob:.2f} | "
                               f"Source: {flow.src_ip} | Dest: {flow.dst_ip} | "
                               f"App: {flow.application_name}")
                    
                    print(f"[*] {log_msg}") # Console output
                    logging.info(log_msg)   # File output

        except Exception as e:
            logging.error(f"Error processing flow: {e}")

# --- INITIALIZATION ---
if __name__ == "__main__":
    # Load your optimized model and feature list
    try:
        loaded_model = joblib.load('best_traffic_model.pkl')
        loaded_features = joblib.load('feature_names.pkl')
    except FileNotFoundError:
        print("Error: Model files not found. Run training script first.")
        exit()

    label_map = {0: "Normal", 1: "VPN", 2: "Proxy", 3: "Torrent"}

    print("--- Network Guardian Active ---")
    print("Sniffing on interface 'eth0'... (Ctrl+C to stop)")

    # Start the background sniffer
    streamer = NFStreamer(
        source="eth0", # Change to your interface name
        statistical_analysis=True,
        udps=NetworkGuardian(user_data={
            'model': loaded_model,
            'feature_names': loaded_features,
            'labels': label_map
        })
    )

    for flow in streamer:
        pass # Keep the main thread alive