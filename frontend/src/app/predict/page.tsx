"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { UploadCloud, Loader2 } from "lucide-react";
import Image from "next/image";

interface PredictionResult {
  id: number;
  predicted_stage: string;
  confidence: number;
}

export default function PredictPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(false);
  const router = useRouter();

  const handleFileChange = (file: File) => {
    setFile(file);
    setResult(null);
    setErr("");

    const reader = new FileReader();
    reader.onloadend = () => {
      if (typeof reader.result === "string") {
        setPreview(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSubmit = async () => {
    setErr("");
    if (!file) {
      setErr("Please upload an image.");
      return;
    }

    setLoading(true);

    try {
      const token = localStorage.getItem("token");
      if (!token) {
        router.push("/login");
        return;
      }

      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
        body: formData,
      });

      if (!res.ok) throw new Error();

      const data = await res.json();
      setResult(data);
    } catch {
      setErr("Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const getStageInsight = (stage: string) => {
    if (stage.includes("1"))
      return "Early stage hair thinning detected. Preventive care recommended.";
    if (stage.includes("2") || stage.includes("3"))
      return "Moderate hair loss observed. Lifestyle and treatment adjustments advised.";
    return "Advanced hair loss stage. Consider clinical consultation.";
  };

  return (
    <div className="min-h-screen px-6 py-16 bg-gradient-to-br from-slate-950 via-blue-950 to-slate-900 text-white">
      <div className="max-w-5xl mx-auto grid md:grid-cols-2 gap-10 items-start">
        {/* LEFT: UPLOAD */}
        <motion.div
          initial={{ opacity: 0, x: -40 }}
          animate={{ opacity: 1, x: 0 }}
          className="p-6 rounded-3xl bg-white/5 border border-white/10 backdrop-blur-xl"
        >
          <h2 className="text-2xl font-semibold mb-4">Upload Image</h2>

          <div
            className="border-2 border-dashed border-white/20 rounded-3xl p-6 text-center cursor-pointer hover:border-blue-400 transition"
            onClick={() => document.getElementById("fileInput")?.click()}
          >
            <UploadCloud className="mx-auto mb-3 text-blue-400" />
            <p className="text-gray-400">Click or drag image to upload</p>

            <input
              id="fileInput"
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                if (e.target.files?.[0]) {
                  handleFileChange(e.target.files[0]);
                }
              }}
            />
          </div>

          {/* PREVIEW */}
          <div className="relative mt-6 w-full flex justify-center">
            {/* IMAGE */}
            <div className="relative">
              {preview && (
                <Image
                  src={preview}
                  alt="Preview"
                  width={300}
                  height={300}
                  className="rounded-xl shadow-lg"
                />
              )}

              {/* AI HEATMAP OVERLAY */}
              {loading && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 0.6 }}
                  className="absolute inset-0 bg-gradient-radial from-blue-500/40 via-transparent to-transparent blur-xl"
                />
              )}

              {/* SCANNING LINE */}
              {loading && (
                <motion.div
                  initial={{ y: -500 }}
                  animate={{ y: 100 }}
                  transition={{ duration: 1.5, repeat: Infinity }}
                  className="absolute left-0 right-0 h-8 bg-gradient-to-b from-transparent via-blue-400/40 to-transparent"
                />
              )}

              {/* FOCUS SPOTS */}
              {loading && (
                <>
                  <motion.div
                    animate={{ scale: [1, 1.4, 1], opacity: [0.3, 0.8, 0.3] }}
                    transition={{ duration: 2, repeat: Infinity }}
                    className="absolute top-10 left-16 w-16 h-16 bg-blue-500/30 rounded-full blur-xl"
                  />
                  <motion.div
                    animate={{ scale: [1, 1.4, 1], opacity: [0.3, 0.8, 0.3] }}
                    transition={{ duration: 2, repeat: Infinity, delay: 0.5 }}
                    className="absolute bottom-10 right-10 w-20 h-20 bg-purple-500/30 rounded-full blur-xl"
                  />
                </>
              )}
            </div>
          </div>

          {/* BUTTON */}
          <motion.button
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.97 }}
            onClick={handleSubmit}
            disabled={loading}
            className="mt-6 w-full py-3 rounded-4xl bg-blue-600 hover:bg-blue-700 transition"
          >
            {loading ? "Analyzing..." : "Run Prediction"}
          </motion.button>

          {err && <p className="text-red-400 mt-3 text-sm">{err}</p>}
        </motion.div>

        {/* RIGHT: RESULT */}
        <motion.div
          initial={{ opacity: 0, x: 40 }}
          animate={{ opacity: 1, x: 0 }}
          className="p-6 rounded-3xl bg-white/5 border border-white/10 backdrop-blur-xl"
        >
          <h2 className="text-2xl font-semibold mb-4">AI Analysis</h2>

          {/* LOADING */}
          {loading && (
            <div className="flex flex-col items-center justify-center py-10">
              <Loader2 className="animate-spin text-blue-400 mb-3" />
              <p className="text-gray-400">Processing image...</p>
            </div>
          )}

          {/* RESULT */}
          {result && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="space-y-4"
            >
              {/* STAGE */}
              <div>
                <p className="text-gray-400 text-sm">Detected Stage</p>
                <h3 className="text-3xl font-bold text-blue-400">
                  {result.predicted_stage}
                </h3>
              </div>

              {/* CONFIDENCE BAR */}
              <div>
                <p className="text-gray-400 text-sm mb-1">Confidence</p>
                <div className="w-full h-3 bg-white/10 rounded-full overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${result.confidence * 100}%` }}
                    transition={{ duration: 1 }}
                    className="h-full bg-blue-500"
                  />
                </div>
                <p className="text-sm mt-1 text-gray-300">
                  {(result.confidence * 100).toFixed(2)}%
                </p>
              </div>

              {/* INSIGHT */}
              <div className="p-4 rounded-xl bg-white/5 border border-white/10">
                <p className="text-sm text-gray-300">
                  {getStageInsight(result.predicted_stage)}
                </p>
              </div>

              {/* META */}
              <p className="text-xs text-gray-500">
                Prediction ID: {result.id}
              </p>
            </motion.div>
          )}

          {!loading && !result && (
            <p className="text-gray-500 text-sm">
              Upload an image to begin analysis.
            </p>
          )}
        </motion.div>
      </div>
    </div>
  );
}
