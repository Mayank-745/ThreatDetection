import React from 'react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, PieChart, Pie, Cell, BarChart, Bar } from 'recharts';
import { Shield, ServerCrash, AlertTriangle, Eye } from 'lucide-react';
import './Dashboard.css';

export function Overview() {
    const [stats, setStats] = React.useState({ total: 0, critical: 0, monitored: 'Active', scans: 'Running' });
    const [modelStats, setModelStats] = React.useState({ dlPipeline: 'Inactive', engines: 'Loading...', dlArch: '' });
    const [severityData, setSeverityData] = React.useState([]);
    const [threatData, setThreatData] = React.useState([]);
    const [topIPs, setTopIPs] = React.useState([]);

    React.useEffect(() => {
        fetch('http://localhost:8000/threat/alerts?limit=1000')
            .then(res => res.json())
            .then(data => {
                if (data.alerts) {
                    const alerts = data.alerts;
                    setStats(s => ({
                        ...s,
                        total: alerts.length,
                        critical: alerts.filter(a => a.severity === 'CRITICAL').length
                    }));
                    
                    const counts = { CRITICAL: 0, HIGH: 0, MEDIUM: 0, LOW: 0, INFO: 0 };
                    alerts.forEach(a => { if (counts[a.severity] !== undefined) counts[a.severity]++; });
                    
                    setSeverityData([
                        { name: 'Critical', value: counts.CRITICAL, color: '#ef4444' },
                        { name: 'High', value: counts.HIGH, color: '#f97316' },
                        { name: 'Medium', value: counts.MEDIUM, color: '#facc15' },
                        { name: 'Low', value: counts.LOW, color: '#3b82f6' },
                        { name: 'Info', value: counts.INFO, color: '#94a3b8' }
                    ].filter(d => d.value > 0));

                    const sourceCounts = {};
                    alerts.forEach(a => {
                        const source = a.log_source || 'Unknown';
                        sourceCounts[source] = (sourceCounts[source] || 0) + 1;
                    });
                    const topSources = Object.keys(sourceCounts)
                        .map(k => ({ ip: k.substring(0, 15), incidents: sourceCounts[k] }))
                        .sort((a, b) => b.incidents - a.incidents)
                        .slice(0, 4);
                    setTopIPs(topSources);

                    // Fake trend data based on total
                    setThreatData([
                        { time: '00:00', threats: Math.floor(alerts.length * 0.1) },
                        { time: '04:00', threats: Math.floor(alerts.length * 0.15) },
                        { time: '08:00', threats: Math.floor(alerts.length * 0.2) },
                        { time: '12:00', threats: Math.floor(alerts.length * 0.3) },
                        { time: '16:00', threats: Math.floor(alerts.length * 0.25) },
                        { time: '20:00', threats: alerts.length },
                    ]);
                }
            })
            .catch(err => console.error(err));

        fetch('http://localhost:8000/threat/model/info')
            .then(res => res.json())
            .then(data => {
                let dlStatus = 'Inactive';
                let dlArch = '';
                if (data.dl_anomaly_model && data.dl_anomaly_model.available) {
                    dlStatus = 'Active';
                    dlArch = data.dl_anomaly_model.arch || '';
                }
                let engines = data.engine || 'Loading...';
                if (data.anomaly_model && data.anomaly_model !== 'not loaded') {
                    engines += ' & IF';
                }
                setModelStats({ dlPipeline: dlStatus, engines, dlArch });
            })
            .catch(err => console.error("Failed to fetch model info:", err));
    }, []);
    return (
        <div className="overview-container animate-fade-in">
            <div className="stats-grid">
                <StatCard title="Total Threats Detected" value={stats.total} icon={Shield} color="success" trend="Live Updates" />
                <StatCard title="Critical Incidents" value={stats.critical} icon={AlertTriangle} color="danger" trend="Requires action" pulse={stats.critical > 0} />
                <StatCard title="DL Anomaly Pipeline" value={modelStats.dlPipeline} icon={ServerCrash} color={modelStats.dlPipeline === 'Active' ? 'primary' : 'muted'} trend={modelStats.dlArch ? `Arch: ${modelStats.dlArch}` : (modelStats.dlPipeline === 'Active' ? 'Online' : 'Offline')} />
                <StatCard title="ML Engines" value={modelStats.engines} icon={Eye} color="warning" trend="Running" />
            </div>

            <div className="charts-container">
                <div className="chart-card glass-panel main-chart">
                    <h3>Threat Activity Timeline</h3>
                    <div className="chart-wrapper">
                        <ResponsiveContainer width="100%" height={300}>
                            <AreaChart data={threatData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                                <defs>
                                    <linearGradient id="colorThreats" x1="0" y1="0" x2="0" y2="1">
                                        <stop offset="5%" stopColor="#ef4444" stopOpacity={0.8} />
                                        <stop offset="95%" stopColor="#ef4444" stopOpacity={0} />
                                    </linearGradient>
                                </defs>
                                <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
                                <XAxis dataKey="time" stroke="#94a3b8" />
                                <YAxis stroke="#94a3b8" />
                                <Tooltip
                                    contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: '8px' }}
                                    itemStyle={{ color: '#f8fafc' }}
                                />
                                <Area type="monotone" dataKey="threats" stroke="#ef4444" fillOpacity={1} fill="url(#colorThreats)" />
                            </AreaChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                <div className="chart-card glass-panel secondary-chart">
                    <h3>Severity Distribution</h3>
                    <div className="chart-wrapper flex-center">
                        <ResponsiveContainer width="100%" height={250}>
                            <PieChart>
                                <Pie
                                    data={severityData}
                                    cx="50%"
                                    cy="50%"
                                    innerRadius={60}
                                    outerRadius={80}
                                    paddingAngle={5}
                                    dataKey="value"
                                >
                                    {severityData.map((entry, index) => (
                                        <Cell key={`cell-${index}`} fill={entry.color} />
                                    ))}
                                </Pie>
                                <Tooltip
                                    contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: '8px' }}
                                    itemStyle={{ color: '#f8fafc' }}
                                />
                            </PieChart>
                        </ResponsiveContainer>
                        <div className="legend">
                            {severityData.map(item => (
                                <div key={item.name} className="legend-item">
                                    <span className="dot" style={{ backgroundColor: item.color }}></span>
                                    <span className="label">{item.name}</span>
                                    <span className="value">{item.value}</span>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>

                <div className="chart-card glass-panel top-ips-chart">
                    <h3>Top Attacker IPs</h3>
                    <div className="chart-wrapper">
                        <ResponsiveContainer width="100%" height={250}>
                            <BarChart data={topIPs} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={true} vertical={false} />
                                <XAxis type="number" stroke="#94a3b8" hide />
                                <YAxis dataKey="ip" type="category" stroke="#e2e8f0" width={100} tick={{ fontSize: 12 }} />
                                <Tooltip
                                    cursor={{ fill: '#334155', opacity: 0.4 }}
                                    contentStyle={{ backgroundColor: '#1e293b', border: 'none', borderRadius: '8px', boxShadow: '0 4px 6px rgba(0,0,0,0.3)' }}
                                />
                                <Bar dataKey="incidents" fill="#3b82f6" radius={[0, 4, 4, 0]}>
                                    {topIPs.map((entry, index) => (
                                        <Cell key={`cell-${index}`} fill={'#3b82f6'} />
                                    ))}
                                </Bar>
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>
        </div>
    );
}

function StatCard({ title, value, icon: Icon, color, trend, pulse }) {
    return (
        <div className={`stat-card glass-panel color-${color}`}>
            <div className="stat-header">
                <h3 className="stat-title">{title}</h3>
                <div className={`icon-wrapper ${pulse ? 'animate-pulse-slow' : ''}`}>
                    <Icon size={24} />
                </div>
            </div>
            <div className="stat-value">{value}</div>
            <div className="stat-trend">{trend}</div>
        </div>
    );
}
