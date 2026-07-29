import React from 'react';
import './Dashboard.css';

export function Sidebar({ items, activeTab, onTabChange }) {
    return (
        <aside className="sidebar glass-panel">
            <div className="brand">
                <div className="logo-icon"></div>
                <h2>AEGIS</h2>
            </div>

            <nav className="nav-menu">
                {items.map((item) => {
                    const Icon = item.icon;
                    return (
                        <button
                            key={item.id}
                            className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
                            onClick={() => onTabChange(item.id)}
                        >
                            <Icon className="icon" size={20} />
                            <span>{item.label}</span>
                            {activeTab === item.id && <div className="active-indicator"></div>}
                        </button>
                    );
                })}
            </nav>

            <div className="sidebar-footer">
                <div className="status-badge valid">
                    <span className="dot"></span>
                    Secure Connection
                </div>
            </div>
        </aside>
    );
}
