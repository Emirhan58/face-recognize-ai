import joblib, numpy as np, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="face_db.pkl")
ap.add_argument("--name", required=True)
ap.add_argument("--min_cos", type=float, default=0.20)
args = ap.parse_args()

db = joblib.load(args.db)
E = db["persons"].get(args.name)
if E is None: raise SystemExit("Kişi yok")
proto = E.mean(axis=0); proto /= (np.linalg.norm(proto)+1e-8)
cos = E @ proto
keep = cos >= args.min_cos
kept = E[keep]
print(f"{args.name}: {E.shape[0]} -> {kept.shape[0]} (kept), threshold={args.min_cos}")
db["persons"][args.name] = kept.astype(np.float32)
db["protos"][args.name]  = (kept.mean(axis=0)/ (np.linalg.norm(kept.mean(axis=0))+1e-8)).astype(np.float32)
joblib.dump(db, args.db + ".tmp")
import os; os.replace(args.db + ".tmp", args.db)
print("DB güncellendi.")