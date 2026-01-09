
import React from 'react';
import {
    ResponsiveContainer,
    ScatterChart,
    CartesianGrid,
    XAxis,
    YAxis,
    Tooltip,
    Legend,
    Scatter,
    Line,
} from 'recharts';

interface RegressionPlotProps {
    data: { actual: number; predicted: number }[];
    r2: number;
}

export const RegressionPlot: React.FC<RegressionPlotProps> = ({ data, r2 }) => {
    const domain = [
        Math.min(0, ...data.map(d => Math.min(d.actual, d.predicted))),
        Math.max(1, ...data.map(d => Math.max(d.actual, d.predicted)))
    ];

    return (
        <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 5, right: 20, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#4A5568" />
                <XAxis 
                    type="number" 
                    dataKey="actual" 
                    name="Actual Value" 
                    domain={domain}
                    label={{ value: 'Actual Values', position: 'insideBottom', offset: -5, fill: '#A0AEC0' }}
                    stroke="#A0AEC0"
                />
                <YAxis 
                    type="number" 
                    dataKey="predicted" 
                    name="Predicted Value" 
                    domain={domain}
                    label={{ value: 'Predicted Values', angle: -90, position: 'insideLeft', fill: '#A0AEC0' }}
                    stroke="#A0AEC0"
                />
                <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    contentStyle={{ backgroundColor: '#1A202C', border: '1px solid #4A5568' }}
                    labelStyle={{ color: '#E2E8F0' }}
                />
                <Legend wrapperStyle={{ color: '#E2E8F0' }} />
                <Scatter name={`Observations (R² = ${r2.toFixed(2)})`} data={data} fill="#818CF8" />
                <Line
                    type="linear"
                    dataKey={(d) => d.actual}
                    data={[{actual: domain[0], predicted: domain[0]}, {actual: domain[1], predicted: domain[1]}]}
                    stroke="#718096"
                    strokeWidth={2}
                    dot={false}
                    strokeDasharray="5 5"
                    name="Perfect Fit"
                    legendType="none"
                />
            </ScatterChart>
        </ResponsiveContainer>
    );
};
