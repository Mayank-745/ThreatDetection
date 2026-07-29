import React, { useState, useEffect } from 'react';
import { Upload, FileText, Activity, Shield, AlertTriangle, CheckCircle, Loader2, Zap, BarChart3, Database, Search, Filter } from 'lucide-react';
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, BarChart, Bar, XAxis, YAxis, CartesianGrid } from 'recharts';
import './Dashboard.css';

const PcapAnalyzer = () => {
    const [file, setFile] = useState(null);
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [results, setResults] = useState(null);
    const [error, setError] = useState(null);
    const [currentStage, setCurrentStage] = useState(0); // 0: upload, 1: zeek, 2: cic, 3: inference
    const [summary, setSummary] = useState(null);

    const stages = [
        { id: 1, name: 'Zeek Processing', icon: Database, desc: 'Extracting connection logs and metadata' },
        { id: 2, name: 'CICFlowMeter', icon: Activity, desc: 'Generating 80+ network traffic features' },
        { id: 3, name: 'AI Inference', icon: Zap, desc: 'Hybrid XGBoost + DL Anomaly Detection' }
    ];

    useEffect(() => {
        if (isAnalyzing) {
            const timer = setInterval(() => {
                setCurrentStage(prev => {
                    if (prev < 3) return prev + 1;
                    return prev;
                });
            }, 3000);
            return () => clearInterval(timer);
        }
    }, [isAnalyzing]);

    const handleFileChange = (e) => {
        const selectedFile = e.target.files[0];
        if (selectedFile && (selectedFile.name.endsWith('.pcap') || selectedFile.name.endsWith('.pcapng'))) {
            setFile(selectedFile);
            setError(null);
            setResults(null);
            setSummary(null);
        } else {
            setError('Please select a valid .pcap or .pcapng file.');
            setFile(null);
        }
    };

    const handleAnalyze = async () => {
        if (!file) return;

        setIsAnalyzing(true);
        setCurrentStage(1);
        setResults(null);
        setError(null);

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('http://localhost:8000/traffic/analyze-pcap', {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error('Analysis failed. Ensure the backend is running and supports PCAP analysis.');
            }

            const data = await response.json();
            setResults(data);
            
            // Calculate summary
            const attackCount = data.filter(r => r.final_verdict === 'ATTACK').length;
            const safeCount = data.length - attackCount;
            const anomalyCount = data.filter(r => r.autoencoder.is_dl_anomaly).length;
            
            const severityCounts = { CRITICAL: 0, HIGH: 0, MEDIUM: 0, LOW: 0 };
            data.forEach(r => { if(severityCounts[r.severity] !== undefined) severityCounts[r.severity]++; });

            setSummary({
                total: data.length,
                attacks: attackCount,
                safe: safeCount,
                anomalies: anomalyCount,
                severityData: [
                    { name: 'Critical', value: severityCounts.CRITICAL, color: '#f85149' },
                    { name: 'High', value: severityCounts.HIGH, color: '#d29922' },
                    { name: 'Medium', value: severityCounts.MEDIUM, color: '#00f2ff' },
                    { name: 'Low', value: severityCounts.LOW, color: '#3fb950' }
                ].filter(d => d.value > 0)
            });
            setCurrentStage(3);
        } catch (err) {
            setError(err.message);
        } finally {
            setIsAnalyzing(false);
        }
    };

    const [searchTerm, setSearchTerm] = useState('');

    const filteredResults = results ? results.filter(r => 
        r.flow_id.toLowerCase().includes(searchTerm.toLowerCase())
    ) : [];

    return (
        <div className="traffic-analyzer-container animate-fade-in">
            <div className="analyzer-header">
                <div className="title-group">
                    <Zap className="header-icon text-accent" />
                    <div>
                        <h2>Raw Traffic Forensics</h2>
                        <p>End-to-end PCAP extraction and multi-model threat verdict pipeline</p>
                    </div>
                </div>
                {results && (
                    <button className="secondary-btn" onClick={() => { setResults(null); setFile(null); setSummary(null); setSearchTerm(''); }}>
                        Analyze New PCAP
                    </button>
                )}
            </div>

            {!results ? (
                <div className="upload-section glass-panel">
                    <div className={`pcap-drop-zone ${file ? 'has-file' : ''}`}>
                        <input 
                            type="file" 
                            id="pcap-upload" 
                            onChange={handleFileChange} 
                            accept=".pcap,.pcapng"
                            hidden 
                        />
                        <label htmlFor="pcap-upload" className="drop-content">
                            {file ? (
                                <div className="file-preview animate-fade-in">
                                    <div className="icon-circle">
                                        <FileText size={40} className="text-accent" />
                                    </div>
                                    <div className="file-details">
                                        <span className="name">{file.name}</span>
                                        <span className="size">{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                                    </div>
                                </div>
                            ) : (
                                <div className="upload-placeholder">
                                    <Upload size={48} className="text-muted mb-4" />
                                    <h3>Initialize Traffic Ingestion</h3>
                                    <p>Select a PCAP file to begin deep feature extraction</p>
                                </div>
                            )}
                        </label>
                    </div>

                    {isAnalyzing && (
                        <div className="pipeline-status mt-8">
                            <div className="stages-flow">
                                {stages.map((stage, idx) => (
                                    <div key={stage.id} className={`stage-item ${currentStage >= stage.id ? 'active' : ''} ${currentStage === stage.id ? 'current' : ''}`}>
                                        <div className="stage-icon">
                                            {currentStage > stage.id ? <CheckCircle size={20} /> : <stage.icon size={20} />}
                                        </div>
                                        <div className="stage-info">
                                            <h4>{stage.name}</h4>
                                            <p>{stage.desc}</p>
                                        </div>
                                        {idx < stages.length - 1 && <div className="stage-connector"></div>}
                                    </div>
                                ))}
                            </div>
                            <div className="analysis-progress-bar">
                                <div className="progress-fill" style={{ width: `${(currentStage / 3) * 100}%` }}></div>
                            </div>
                        </div>
                    )}

                    {!isAnalyzing && (
                        <div className="action-area mt-8">
                            {error && <div className="error-banner mb-4"><AlertTriangle size={18} /> {error}</div>}
                            <button 
                                className="analyze-btn-premium"
                                onClick={handleAnalyze}
                                disabled={!file}
                            >
                                <Activity size={20} className="mr-2" />
                                Execute Analysis Pipeline
                            </button>
                        </div>
                    )}
                </div>
            ) : (
                <div className="results-view animate-fade-in">
                    <div className="summary-dashboard grid grid-cols-3 gap-6 mb-8">
                        <div className="summary-card glass-panel">
                            <div className="card-top">
                                <h3>Verdict Distribution</h3>
                                <BarChart3 size={20} className="text-muted" />
                            </div>
                            <div className="chart-container-mini">
                                <ResponsiveContainer width="100%" height={150}>
                                    <PieChart>
                                        <Pie
                                            data={[
                                                { name: 'Safe', value: summary.safe, color: '#10b981' },
                                                { name: 'Threat', value: summary.attacks, color: '#ef4444' }
                                            ]}
                                            cx="50%" cy="50%" innerRadius={40} outerRadius={60} paddingAngle={5} dataKey="value"
                                        >
                                            <Cell fill="#3fb950" />
                                            <Cell fill="#f85149" />
                                        </Pie>
                                        <Tooltip />
                                    </PieChart>
                                </ResponsiveContainer>
                                <div className="chart-stats">
                                    <div className="stat-item"><span className="dot safe"></span> Safe: {summary.safe}</div>
                                    <div className="stat-item"><span className="dot threat"></span> Threat: {summary.attacks}</div>
                                </div>
                            </div>
                        </div>

                        <div className="summary-card glass-panel">
                            <div className="card-top">
                                <h3>Severity Breakdown</h3>
                                <Shield size={20} className="text-muted" />
                            </div>
                            <div className="chart-container-mini">
                                <ResponsiveContainer width="100%" height={150}>
                                    <BarChart data={summary.severityData}>
                                        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(240, 246, 252, 0.05)" />
                                        <XAxis dataKey="name" hide />
                                        <YAxis hide />
                                        <Tooltip contentStyle={{ backgroundColor: '#0d1117', border: '1px solid rgba(240, 246, 252, 0.1)', borderRadius: '12px' }} />
                                        <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                                            {summary.severityData.map((entry, index) => (
                                                <Cell key={`cell-${index}`} fill={entry.color} />
                                            ))}
                                        </Bar>
                                    </BarChart>
                                </ResponsiveContainer>
                                <div className="severity-legend">
                                    {summary.severityData.map(d => (
                                        <div key={d.name} className="sev-item" style={{ color: d.color }}>{d.name}: {d.value}</div>
                                    ))}
                                </div>
                            </div>
                        </div>

                        <div className="summary-card glass-panel stats-focus">
                            <div className="card-top">
                                <h3>DL Anomalies</h3>
                                <Activity size={20} className="text-warning" />
                            </div>
                            <div className="anomaly-counter">
                                <span className="huge-number text-warning">{summary.anomalies}</span>
                                <span className="label">Suspicious Patterns Detected</span>
                            </div>
                            <div className="anomaly-footer">
                                <span className="text-muted text-sm">Deep Learning Confidence: High</span>
                            </div>
                        </div>
                    </div>

                    <div className="flows-header mb-4">
                        <div className="flex items-center gap-4">
                            <h3>Analyzed Flow Records</h3>
                            <span className="badge-outline">{filteredResults.length} Flows</span>
                        </div>
                        <div className="filters-group">
                             <div className="search-mini">
                                <Search size={14} />
                                <input 
                                    type="text" 
                                    placeholder="Filter flow ID..." 
                                    value={searchTerm}
                                    onChange={(e) => setSearchTerm(e.target.value)}
                                />
                             </div>
                        </div>
                    </div>

                    <div className="verdict-grid">
                        {filteredResults.map((res, idx) => (
                            <div key={idx} className={`verdict-card glass-panel ${res.final_verdict === 'ATTACK' ? 'is-threat' : 'is-safe'}`}>
                                <div className="card-glow"></div>
                                <div className="card-header">
                                    <div className="flow-info">
                                        <span className="flow-tag">FLOW</span>
                                        <span className="flow-id">{res.flow_id}</span>
                                    </div>
                                    <span className={`severity-pill ${res.severity.toLowerCase()}`}>{res.severity}</span>
                                </div>
                                
                                <div className="model-insights">
                                    <div className="insight-row">
                                        <span className="m-name">XGBoost Verdict</span>
                                        <span className={`m-val ${res.xgboost.threat_label !== 'Normal' ? 'text-danger' : 'text-success'}`}>{res.xgboost.threat_label}</span>
                                        <div className="m-progress">
                                            <div className="m-fill" style={{ width: `${res.xgboost.confidence * 100}%`, backgroundColor: res.xgboost.threat_label !== 'Normal' ? '#ef4444' : '#10b981' }}></div>
                                        </div>
                                    </div>
                                    <div className="insight-row">
                                        <span className="m-name">DL Anomaly Score</span>
                                        <span className={`m-val ${res.autoencoder.is_dl_anomaly ? 'text-warning' : 'text-muted'}`}>
                                            {res.autoencoder.dl_anomaly_score.toFixed(4)}
                                        </span>
                                        <div className="m-progress">
                                            <div className="m-fill bg-warning" style={{ width: `${Math.min(res.autoencoder.dl_anomaly_score * 10, 100)}%` }}></div>
                                        </div>
                                    </div>
                                </div>

                                <div className="card-footer">
                                    {res.final_verdict === 'ATTACK' ? (
                                        <div className="final-verdict threat">
                                            <AlertTriangle size={16} />
                                            <span>THREAT DETECTED</span>
                                        </div>
                                    ) : (
                                        <div className="final-verdict safe">
                                            <CheckCircle size={16} />
                                            <span>TRAFFIC SECURE</span>
                                        </div>
                                    )}
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
            )}
        </div>
    );
};

export default PcapAnalyzer;

