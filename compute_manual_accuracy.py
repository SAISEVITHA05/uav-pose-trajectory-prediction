"""
compute_manual_accuracy.py
--------------------------
Calculates true precision/accuracy on the 50 sampled video frames
after you fill in 'is_correct(1/0)' in manual_check/verification_template.csv.
"""

import os
import csv
import sys

def evaluate(template_csv="manual_check/verification_template.csv"):
    if not os.path.exists(template_csv):
        print(f"File not found: {template_csv}")
        return

    total_evaluated = 0
    correct_count = 0
    unmarked_count = 0
    
    with open(template_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mark = row.get('is_correct(1/0)', '').strip()
            if mark == '1':
                correct_count += 1
                total_evaluated += 1
            elif mark == '0':
                total_evaluated += 1
            else:
                unmarked_count += 1

    print("\n" + "="*50)
    print("MANUAL VERIFICATION EVALUATION REPORT")
    print(f"Total entries in CSV: {total_evaluated + unmarked_count}")
    print(f"Evaluated by user:   {total_evaluated}")
    print(f"Marked Correct (1):  {correct_count}")
    print(f"Marked Incorrect (0): {total_evaluated - correct_count}")
    print(f"Unmarked rows:       {unmarked_count}")
    
    if total_evaluated > 0:
        accuracy = (correct_count / total_evaluated) * 100.0
        print(f"True Detection Accuracy: {accuracy:.2f}% ({correct_count}/{total_evaluated})")
    else:
        print("No rows evaluated yet. Open manual_check/verification_template.csv, fill in 1 (correct) or 0 (incorrect) in the 'is_correct(1/0)' column, and run this script again.")
    print("="*50 + "\n")

if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "manual_check/verification_template.csv"
    evaluate(csv_file)
