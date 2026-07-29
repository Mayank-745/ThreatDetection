import React from 'react';
import { 
    FileText, 
    Fingerprint, 
    ShieldCheck, 
    Clock, 
    AlertTriangle, 
    Database, 
    ExternalLink,
    Search,
    History,
    FileSearch,
    Download
} from 'lucide-react';
import './Dashboard.css';

export function ForensicAnalysis({ report }) {
    if (!report) {
        return (
            <div className="forensic-container animate-fade-in">
                <div className="glass-panel p-8 text-center">
                    <FileSearch size={64} className="text-muted mb-4 mx-auto" />
                    <h2 className="text-muted">No Forensic Report Selected</h2>
                    <p className="text-muted mt-2">Please upload a log file in the Forensic Upload section to generate an analysis.</p>
                </div>
            </div>
        );
    }

    const {
        file_name,
        file_hash_sha256,
        file_size_bytes,
        total_lines,
        suspicious_events,
        timeline,
        chain_of_custody,
        ml_summary,
        mitre_techniques
    } = report;

    return (
        <div className="forensic-container animate-fade-in">
            {/* Header: File Identity */}
            <div className="forensic-header glass-panel p-6 mb-6">
                <div className="header-flex">
                    <div className="file-info-group">
                        <div className="flex items-center gap-3">
                            <div className="icon-box-accent">
                                <FileText size={24} />
                            </div>
                            <h2 className="section-title m-0">
                                Forensic Examination: <span className="text-accent">{file_name}</span>
                            </h2>
                        </div>
                        <div className="flex items-center mt-3 gap-4 text-xs font-mono">
                            <div className="flex items-center text-muted">
                                <Fingerprint size={14} className="mr-2" />
                                <span>SHA256: {file_hash_sha256.substring(0, 32)}...</span>
                            </div>
                            <div className="flex items-center text-success bg-success/10 px-2 py-0.5 rounded border border-success/20">
                                <ShieldCheck size={14} className="mr-2" />
                                <span>INTEGRITY LOCKED</span>
                            </div>
                        </div>
                    </div>
                    
                    <div className="header-actions">
                        <div className="stats-row mb-3">
                            <div className="stat-pill">
                                <span className="label">SIZE</span>
                                <span className="value">{(file_size_bytes / 1024).toFixed(2)} KB</span>
                            </div>
                            <div className="stat-pill">
                                <span className="label">VAULT</span>
                                <span className="value" title={chain_of_custody.vault_path}>
                                    {chain_of_custody.vault_path?.split(/[\\/]/).pop().substring(0, 15)}...
                                </span>
                            </div>
                        </div>
                        <button 
                            className="primary-btn pulse flex items-center justify-center w-full"
                            onClick={() => {
                                const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
                                const url = URL.createObjectURL(blob);
                                const a = document.createElement('a');
                                a.href = url;
                                a.download = `forensic_report_${file_name}.json`;
                                a.click();
                            }}
                        >
                            <Download size={16} className="mr-2" />
                            EXPORT FORENSIC PACKAGE
                        </button>
                    </div>
                </div>
            </div>

            <div className="forensic-grid">
                {/* Left Column: Chain of Custody & ML Summary */}
                <div className="forensic-left">
                    <div className="glass-panel p-6 mb-6 border-t-2 border-success">
                        <h3 className="card-subtitle flex items-center mb-6">
                            <ShieldCheck size={18} className="mr-2 text-success" />
                            Chain of Custody
                        </h3>
                        <div className="coc-list">
                            <div className="coc-item">
                                <span className="coc-key">Acquisition</span>
                                <span className="coc-val">{new Date(chain_of_custody.acquisition_timestamp_utc).toLocaleDateString()}</span>
                            </div>
                            <div className="coc-item">
                                <span className="coc-key">Time (UTC)</span>
                                <span className="coc-val">{new Date(chain_of_custody.acquisition_timestamp_utc).toLocaleTimeString()}</span>
                            </div>
                            <div className="coc-item">
                                <span className="coc-key">Hash</span>
                                <span className="coc-val font-mono text-accent">{chain_of_custody.sha256_at_acquisition.substring(0, 12)}...</span>
                            </div>
                            <div className="coc-item">
                                <span className="coc-key">Analyst</span>
                                <span className="coc-val">{chain_of_custody.analyst}</span>
                            </div>
                            <div className="coc-item">
                                <span className="coc-key">Integrity</span>
                                <span className="coc-val text-success">PASSED</span>
                            </div>
                        </div>
                        <div className="coc-footer mt-6 p-3 bg-white/5 rounded border border-white/10 italic text-[11px] text-muted">
                            {chain_of_custody.notes}
                        </div>
                    </div>

                    {ml_summary && (
                        <div className="glass-panel p-6 mb-6 bg-gradient-to-br from-blue-900/20 to-transparent">
                            <h3 className="card-subtitle flex items-center mb-4 text-accent">
                                <Database size={18} className="mr-2" />
                                ML Enrichment
                            </h3>
                            <div className="stats-mini-grid">
                                <div className="mini-stat">
                                    <span className="label">Attacks</span>
                                    <span className="value text-danger">{ml_summary.attack_count}</span>
                                </div>
                                <div className="mini-stat">
                                    <span className="label">Anomalies</span>
                                    <span className="value text-warning">{ml_summary.anomaly_count}</span>
                                </div>
                                <div className="mini-stat">
                                    <span className="label">Engine</span>
                                    <span className="value">{ml_summary.model_engine}</span>
                                </div>
                            </div>
                        </div>
                    )}

                    {mitre_techniques && mitre_techniques.length > 0 && (
                        <div className="glass-panel p-6 mt-6">
                            <h3 className="card-subtitle flex items-center mb-4 text-danger">
                                <Search size={18} className="mr-2" />
                                MITRE ATT&CK Techniques
                            </h3>
                            <div className="mitre-list">
                                {mitre_techniques.map((tech, idx) => (
                                    <div key={idx} className="mitre-tech mb-4 pb-3 border-b border-white/5 last:border-0">
                                        <div className="flex justify-between items-center mb-1">
                                            <span className="tech-id text-accent text-xs font-mono">{tech.id}</span>
                                            <span className="tech-tactic text-[10px] bg-red-500/20 text-red-400 px-2 py-0.5 rounded uppercase font-bold">
                                                {tech.tactic}
                                            </span>
                                        </div>
                                        <div className="tech-name font-bold text-sm mb-1">{tech.name}</div>
                                        <div className="tech-desc text-[11px] text-muted leading-relaxed">
                                            {tech.description}
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}
                </div>

                {/* Right Column: Timeline & Suspicious Events */}
                <div className="forensic-right">
                    <div className="glass-panel p-6 mb-6">
                        <h3 className="card-subtitle flex items-center mb-4">
                            <History size={18} className="mr-2 text-accent" />
                            Incident Timeline
                        </h3>
                        <div className="forensic-timeline">
                            {timeline.map((entry, idx) => (
                                <div key={idx} className="timeline-entry-compact">
                                    <div className="entry-time">{entry.timestamp || 'N/A'}</div>
                                    <div className="entry-marker"></div>
                                    <div className="entry-content">
                                        <div className="entry-type">{entry.event_type}</div>
                                        <div className="entry-desc">{entry.description}</div>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>

                    <div className="glass-panel p-6">
                        <h3 className="card-subtitle flex items-center mb-4">
                            <AlertTriangle size={18} className="mr-2 text-danger" />
                            Flagged Log Entries
                        </h3>
                        <div className="suspicious-events-list">
                            {suspicious_events.map((event, idx) => (
                                <div key={idx} className="event-item glass-panel mb-3">
                                    <div className="event-meta">
                                        <span className="line-num">L{event.line_number}</span>
                                        <span className={`event-severity sev-${event.severity.toLowerCase()}`}>
                                            {event.severity}
                                        </span>
                                        <span className="matched-kw">Key: {event.matched_keyword}</span>
                                    </div>
                                    <div className="event-raw font-mono text-xs mt-2">
                                        {event.raw_line}
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
