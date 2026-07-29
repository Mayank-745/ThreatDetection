import React from 'react';
import './Dashboard.css';
import { Sidebar } from './Sidebar';
import { Overview } from './Overview';
import { ThreatAlerts } from './ThreatAlerts';
import { TimelineView } from './TimelineView';
import { UploadPanel } from './UploadPanel';
import { ForensicAnalysis } from './ForensicAnalysis';
import PcapAnalyzer from './PcapAnalyzer';
import { ShieldAlert, Activity, GitCommit, FileUp, Zap, FileSearch } from 'lucide-react';

export function Dashboard() {
    const [activeTab, setActiveTab] = React.useState('overview');
    const [lastForensicReport, setLastForensicReport] = React.useState(null);

    const renderContent = () => {
        switch (activeTab) {
            case 'overview':
                return <Overview />;
            case 'alerts':
                return <ThreatAlerts />;
            case 'timeline':
                return <TimelineView />;
            case 'upload':
                return <UploadPanel onAnalysisComplete={(report) => {
                    setLastForensicReport(report);
                    // Automatically switch to forensic tab if it's a forensic result
                    if (report.file_hash_sha256) {
                        setActiveTab('forensics');
                    }
                }} />;
            case 'forensics':
                return <ForensicAnalysis report={lastForensicReport} />;
            case 'traffic':
                return <PcapAnalyzer />;
            default:
                return <Overview />;
        }
    };

    const navItems = [
        { id: 'overview', label: 'Dashboard Overview', icon: Activity },
        { id: 'alerts', label: 'Active Threats', icon: ShieldAlert },
        { id: 'timeline', label: 'Attack Timeline', icon: GitCommit },
        { id: 'upload', label: 'Data Ingestion', icon: FileUp },
        { id: 'forensics', label: 'Forensic Analysis', icon: FileSearch },
        { id: 'traffic', label: 'Network Traffic', icon: Zap },
    ];

    return (
        <div className="dashboard-container">
            <div className="cyber-grid-overlay"></div>
            <Sidebar
                items={navItems}
                activeTab={activeTab}
                onTabChange={setActiveTab}
            />
            <main className="main-content glass-panel">
                <header className="dashboard-header">
                    <div className="header-title">
                        <h1 className="main-title">NEXUS CYBER FORENSICS PLATFORM</h1>
                        <div className="system-status">
                            <Zap size={14} className="text-success mr-2" />
                            <span className="pulse">● System Online - Analyzing</span>
                        </div>
                    </div>
                    <div className="user-profile">
                        <div className="avatar">A</div>
                        <span>Admin Control</span>
                    </div>
                </header>

                <div className="content-area animate-fade-in">
                    {renderContent()}
                </div>
            </main>
        </div>
    );
}
