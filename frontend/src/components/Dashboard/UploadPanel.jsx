import React, { useState } from 'react';
import { UploadCloud, FileJson, Loader2, CheckCircle2, FileText, Download, ShieldCheck } from 'lucide-react';
import './Dashboard.css';

export function UploadPanel({ onAnalysisComplete }) {
    const [file, setFile] = useState(null);
    const [uploading, setUploading] = useState(false);
    const [progress, setProgress] = useState(0);
    const [status, setStatus] = useState('idle'); // idle, uploading, complete, error
    const [analysisResult, setAnalysisResult] = useState(null);

    const handleDrop = (e) => {
        e.preventDefault();
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            setFile(e.dataTransfer.files[0]);
        }
    };

    const handleChange = (e) => {
        if (e.target.files && e.target.files[0]) {
            setFile(e.target.files[0]);
        }
    };

    const handleUpload = async () => {
        if (!file) return;
        setUploading(true);
        setStatus('uploading');
        setProgress(30);

        const formData = new FormData();
        formData.append('file', file);

        const isCsv = file.name.toLowerCase().endsWith('.csv');
        const url = isCsv 
            ? 'http://localhost:8000/threat/analyze/upload?max_rows=10000' 
            : 'http://localhost:8000/forensics/analyze';

        try {
            const response = await fetch(url, {
                method: 'POST',
                body: formData,
            });
            
            if (!response.ok) throw new Error('Upload failed');
            
            const data = await response.json();
            console.log("Analysis Result:", data);
            
            setProgress(100);
            setUploading(false);
            setAnalysisResult(data);
            setStatus('complete');

            // Notify parent dashboard
            if (onAnalysisComplete) {
                onAnalysisComplete(data);
            }
        } catch (err) {
            console.error(err);
            setUploading(false);
            setStatus('error');
        }
    };

    const handleReset = () => {
        setFile(null);
        setProgress(0);
        setStatus('idle');
        setAnalysisResult(null);
    };

    return (
        <div className="upload-container animate-fade-in">
            {status !== 'complete' ? (
                <div className="upload-box glass-panel p-8 text-center">
                    <h2 className="mb-4">Forensic Data Ingestion Engine</h2>
                    <p className="text-muted mb-8">Securely upload PCAP, EVTX, or Syslog files for automated analysis.</p>

                    <div
                        className={`drop-zone ${file ? 'has-file' : ''} ${status === 'uploading' ? 'scanning' : ''}`}
                        onDragOver={(e) => e.preventDefault()}
                        onDrop={handleDrop}
                    >
                        {status === 'uploading' && <div className="scan-line"></div>}

                        {file ? (
                            <div className="file-info pulse">
                                <FileText size={48} className="text-accent mb-4 mx-auto" />
                                <h3>{file.name}</h3>
                                <span className="file-size text-muted">{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                            </div>
                        ) : (
                            <div className="upload-prompt">
                                <UploadCloud size={64} className="text-muted mb-4 mx-auto" />
                                <h3>Drag & Drop Log Files Here</h3>
                                <p className="text-sm mt-2">or</p>
                                <label className="browse-btn">
                                    Browse Files
                                    <input type="file" hidden onChange={handleChange} accept=".pcap,.evtx,.log,.csv" />
                                </label>
                            </div>
                        )}
                    </div>

                    {file && status !== 'uploading' && (
                        <div className="actions mt-6">
                            <button className="primary-btn pulse" onClick={handleUpload}>
                                <ShieldCheck size={20} className="mr-2" />
                                Begin Analysis
                            </button>
                            <button className="secondary-btn ml-4" onClick={handleReset}>
                                Cancel
                            </button>
                        </div>
                    )}

                    {status === 'uploading' && (
                        <div className="progress-section mt-8">
                            <div className="flex justify-between mb-2">
                                <span className="text-accent flex items-center">
                                    <Loader2 size={16} className="animate-spin mr-2" />
                                    Parsing logs & extracting IOCs...
                                </span>
                                <span className="font-mono">{progress}%</span>
                            </div>
                            <div className="progress-bar-bg">
                                <div className="progress-bar-fill" style={{ width: `${progress}%` }}></div>
                            </div>
                        </div>
                    )}
                </div>
            ) : (
                <div className="results-panel animate-fade-in">
                    <div className="glass-panel p-8 text-center success-box">
                        <CheckCircle2 size={64} className="text-success mb-4 mx-auto animate-pulse-slow" />
                        <h2>Analysis Complete</h2>
                        <p className="text-muted mt-2 mb-8">
                            File '{file.name}' processed successfully. 
                            {analysisResult?.total_records !== undefined 
                                ? ` Analyzed ${analysisResult.total_records} records. Found ${analysisResult.attack_count} attacks and ${analysisResult.dl_anomaly_count || 0} DL anomalies.`
                                : ` Found ${analysisResult?.suspicious_event_count || 0} suspicious events.`}
                        </p>

                        <div className="report-cards grid grid-cols-2 gap-6 mt-6">
                            <div className="report-card glass-panel hover-glow">
                                <FileJson size={32} className="text-primary mb-4" />
                                <h3>Raw API Response</h3>
                                <p className="text-sm text-muted">Complete JSON payload.</p>
                                <button className="download-btn mt-4" onClick={() => {
                                    const blob = new Blob([JSON.stringify(analysisResult, null, 2)], { type: 'application/json' });
                                    const url = URL.createObjectURL(blob);
                                    const a = document.createElement('a');
                                    a.href = url;
                                    a.download = `report_${file.name}.json`;
                                    a.click();
                                }}>
                                    <Download size={16} className="mr-2" /> Download JSON
                                </button>
                            </div>
                            <div className="report-card glass-panel hover-glow">
                                <FileText size={32} className="text-warning mb-4" />
                                <h3>Investigate</h3>
                                <p className="text-sm text-muted">View alerts in Threat Alerts tab.</p>
                                <button className="download-btn mt-4" onClick={handleReset}>
                                    <ShieldCheck size={16} className="mr-2" /> Acknowledge
                                </button>
                            </div>
                        </div>

                        <button className="link-btn mt-8" onClick={handleReset}>Upload another file</button>
                    </div>
                </div>
            )}
        </div>
    );
}
