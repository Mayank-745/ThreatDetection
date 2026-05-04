import React from 'react';
import './Dashboard.css';
import { Sidebar } from './Sidebar';
import { Overview } from './Overview';
import { ThreatAlerts } from './ThreatAlerts';
import { TimelineView } from './TimelineView';
import { UploadPanel } from './UploadPanel';
import { ShieldAlert, Activity, GitCommit, FileUp } from 'lucide-react';

export function Dashboard() {
    const [activeTab, setActiveTab] = React.useState('overview');

    const renderContent = () => {
        switch (activeTab) {
            case 'overview':
                return <Overview />;
            case 'alerts':
                return <ThreatAlerts />;
            case 'timeline':
                return <TimelineView />;
            case 'upload':
                return <UploadPanel />;
            default:
                return <Overview />;
        }
    };

    const navItems = [
        { id: 'overview', label: 'Dashboard Overview', icon: Activity },
        { id: 'alerts', label: 'Active Threats', icon: ShieldAlert },
        { id: 'timeline', label: 'Attack Timeline', icon: GitCommit },
        { id: 'upload', label: 'Forensic Upload', icon: FileUp },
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
                        <h1>Nexus Cyber Forensics Platform</h1>
                        <span className="system-status pulse">● System Online - Analyzing</span>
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
