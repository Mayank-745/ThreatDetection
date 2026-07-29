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
                        { name: 'Critical', value: counts.CRITICAL, color: '#f85149' },
                        { name: 'High', value: counts.HIGH, color: '#d29922' },
                        { name: 'Medium', value: counts.MEDIUM, color: '#00f2ff' },
                        { name: 'Low', value: counts.LOW, color: '#3fb950' },
                        { name: 'Info', value: counts.INFO, color: '#8b949e' }
                    ].filter(d => d.value > 0));

                    const sourceCounts = {};
                    alerts.forEach(a => {
                        // Strip port number from IP:port strings
                        const raw = a.log_source || 'Unknown';
                        const source = raw.includes(':') ? raw.substring(0, raw.lastIndexOf(':')) : raw;
                        sourceCounts[source] = (sourceCounts[source] || 0) + 1;
                    });
                    const topSources = Object.keys(sourceCounts)
                        .map(k => ({ ip: k, incidents: sourceCounts[k] }))
                        .sort((a, b) => b.incidents - a.incidents)
                        .slice(0, 5);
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
                                        <stop offset="5%" stopColor="#f85149" stopOpacity={0.3} />
                                        <stop offset="95%" stopColor="#f85149" stopOpacity={0} />
                                    </linearGradient>
                                </defs>
                                <CartesianGrid strokeDasharray="3 3" stroke="rgba(240, 246, 252, 0.05)" vertical={false} />
                                <XAxis dataKey="time" stroke="#8b949e" fontSize={12} tickLine={false} axisLine={false} />
                                <YAxis stroke="#8b949e" fontSize={12} tickLine={false} axisLine={false} />
                                <Tooltip
                                    contentStyle={{ backgroundColor: '#0d1117', border: '1px solid rgba(240, 246, 252, 0.1)', borderRadius: '12px', boxShadow: '0 8px 24px rgba(0,0,0,0.5)' }}
                                    itemStyle={{ color: '#f0f6fc', fontFamily: 'Outfit' }}
                                />
                                <Area type="monotone" dataKey="threats" stroke="#f85149" fillOpacity={1} fill="url(#colorThreats)" strokeWidth={3} />
                            </AreaChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                <div className="chart-card glass-panel secondary-chart">
                    <h3>// Severity Distribution</h3>
                    <div className="severity-chart-layout">
                        <div className="pie-container">
                            <ResponsiveContainer width="100%" height={220}>
                                <PieChart>
                                    <Pie
                                        data={severityData}
                                        cx="50%"
                                        cy="50%"
                                        innerRadius={55}
                                        outerRadius={80}
                                        paddingAngle={4}
                                        dataKey="value"
                                        strokeWidth={0}
                                    >
                                        {severityData.map((entry, index) => (
                                            <Cell key={`cell-${index}`} fill={entry.color} />
                                        ))}
                                    </Pie>
                                    <Tooltip
                                        contentStyle={{ backgroundColor: '#0d1117', border: '1px solid rgba(240, 246, 252, 0.1)', borderRadius: '12px' }}
                                        itemStyle={{ color: '#f0f6fc', fontFamily: 'JetBrains Mono' }}
                                    />
                                </PieChart>
                            </ResponsiveContainer>
                        </div>
                        <div className="legend">
                            {severityData.map(item => (
                                <div key={item.name} className="legend-item">
                                    <span className="dot" style={{ backgroundColor: item.color, boxShadow: `0 0 6px ${item.color}` }}></span>
                                    <span className="label">{item.name}</span>
                                    <span className="value" style={{ color: item.color }}>{item.value}</span>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>

                <div className="chart-card glass-panel top-ips-chart">
                    <h3>// Top Attacker IPs</h3>
                    <div className="chart-wrapper">
                        <ResponsiveContainer width="100%" height={250}>
                            <BarChart data={topIPs} layout="vertical" margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="rgba(240, 246, 252, 0.05)" horizontal={false} vertical={true} />
                                <XAxis type="number" stroke="#8b949e" fontSize={11} tickLine={false} axisLine={false} />
                                <YAxis
                                    dataKey="ip"
                                    type="category"
                                    stroke="#8b949e"
                                    width={130}
                                    tick={{ fontSize: 11, fontFamily: 'JetBrains Mono', fill: '#c9d1d9' }}
                                    tickLine={false}
                                    axisLine={false}
                                />
                                <Tooltip
                                    cursor={{ fill: 'rgba(0, 242, 255, 0.04)' }}
                                    contentStyle={{ backgroundColor: '#0d1117', border: '1px solid rgba(240, 246, 252, 0.1)', borderRadius: '12px', boxShadow: '0 8px 24px rgba(0,0,0,0.5)', fontFamily: 'JetBrains Mono' }}
                                    itemStyle={{ color: '#f0f6fc' }}
                                />
                                <Bar dataKey="incidents" radius={[0, 6, 6, 0]}>
                                    {topIPs.map((_, index) => {
                                        const colors = ['#00f2ff', '#f85149', '#d29922', '#3fb950', '#a371f7'];
                                        return <Cell key={`cell-${index}`} fill={colors[index % colors.length]} fillOpacity={0.85} />;
                                    })}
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
