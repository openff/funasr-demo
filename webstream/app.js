/**
 * FunASR WebSocket 实时语音识别客户端
 * 
 * 功能：
 * - WebSocket连接管理
 * - 麦克风音频采集
 * - 实时音频数据传输
 * - 识别结果显示
 */

class ASRClient {
    constructor() {
        // WebSocket连接
        this.websocket = null;
        this.isConnected = false;

        // 音频相关
        this.mediaRecorder = null;
        this.audioContext = null;
        this.audioProcessor = null;
        this.mediaStream = null;
        this.isRecording = false;
        this.audioChunks = [];

        // 音频配置
        this.sampleRate = 16000;
        this.channels = 1;
        this.chunkSize = 1024;

        // 统计信息
        this.stats = {
            connectionStartTime: null,
            recordingStartTime: null,
            resultCount: 0,
            totalDataSize: 0
        };

        // 定时器
        this.statsTimer = null;

        // 初始化
        this.initializeElements();
        this.checkBrowserCompatibility();
        this.startStatsTimer();
    }
    
    initializeElements() {
        // 获取DOM元素
        this.statusElement = document.getElementById('status');
        this.connectBtn = document.getElementById('connectBtn');
        this.recordBtn = document.getElementById('recordBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.summaryBtn = document.getElementById('summaryBtn');
        this.meetingSummaryBtn = document.getElementById('meetingSummaryBtn');
        this.serverUrlInput = document.getElementById('serverUrl');
        this.resultsList = document.getElementById('resultsList');
        this.summarySection = document.getElementById('summarySection');
        this.summaryContent = document.getElementById('summaryContent');
        this.meetingSummarySection = document.getElementById('meetingSummarySection');
        this.meetingSummaryContent = document.getElementById('meetingSummaryContent');

        // 统计元素
        this.connectionTimeElement = document.getElementById('connectionTime');
        this.recordingTimeElement = document.getElementById('recordingTime');
        this.resultCountElement = document.getElementById('resultCount');
        this.dataSizeElement = document.getElementById('dataSize');
    }

    // 浏览器兼容性检查
    checkBrowserCompatibility() {
        const issues = [];

        // 检查WebSocket支持
        if (!window.WebSocket) {
            issues.push('WebSocket不支持');
        }

        // 检查MediaDevices API支持
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            issues.push('麦克风访问API不支持');
        }

        // 检查AudioContext支持
        if (!window.AudioContext && !window.webkitAudioContext) {
            issues.push('Web Audio API不支持');
        }

        // 检查是否为安全上下文（HTTPS或localhost）
        if (location.protocol !== 'https:' && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
            issues.push('需要HTTPS协议或localhost环境');
        }

        // 如果有兼容性问题，显示警告
        if (issues.length > 0) {
            const warningMessage = `⚠️ 浏览器兼容性警告：\n\n${issues.join('\n')}\n\n建议：\n1. 使用Chrome、Firefox、Safari等现代浏览器\n2. 确保使用HTTPS协议访问\n3. 更新浏览器到最新版本`;

            console.warn('浏览器兼容性问题:', issues);

            // 显示警告但不阻止使用
            setTimeout(() => {
                if (confirm(warningMessage + '\n\n是否继续使用？（可能会遇到功能问题）')) {
                    console.log('用户选择继续使用');
                } else {
                    console.log('用户选择退出');
                }
            }, 1000);
        } else {
            console.log('✅ 浏览器兼容性检查通过');
        }
    }
    
    // WebSocket连接管理
    async connect() {
        const serverUrl = this.serverUrlInput.value.trim();
        if (!serverUrl) {
            alert('请输入WebSocket服务器地址');
            return;
        }
        
        try {
            this.updateStatus('🔄 正在连接服务器...', 'connecting');
            
            this.websocket = new WebSocket(serverUrl);
            
            this.websocket.onopen = () => {
                this.isConnected = true;
                this.stats.connectionStartTime = Date.now();
                this.updateStatus('🟢 已连接到服务器', 'connected');
                this.connectBtn.textContent = '断开连接';
                this.recordBtn.disabled = false;
                this.summaryBtn.disabled = false;
                this.meetingSummaryBtn.disabled = false;
                console.log('WebSocket连接已建立');
            };
            
            this.websocket.onmessage = (event) => {
                this.handleMessage(event.data);
            };
            
            this.websocket.onclose = () => {
                this.isConnected = false;
                this.updateStatus('🔴 连接已断开', 'disconnected');
                this.connectBtn.textContent = '连接服务器';
                this.recordBtn.disabled = true;
                this.stopBtn.disabled = true;
                this.summaryBtn.disabled = true;
                this.meetingSummaryBtn.disabled = true;
                if (this.isRecording) {
                    this.stopRecording();
                }
                console.log('WebSocket连接已关闭');
            };
            
            this.websocket.onerror = (error) => {
                console.error('WebSocket错误:', error);
                this.updateStatus('❌ 连接错误', 'disconnected');
            };
            
        } catch (error) {
            console.error('连接失败:', error);
            this.updateStatus('❌ 连接失败', 'disconnected');
            alert('连接失败: ' + error.message);
        }
    }
    
    disconnect() {
        if (this.websocket) {
            this.websocket.close();
            this.websocket = null;
        }
        if (this.isRecording) {
            this.stopRecording();
        }
    }
    
    // 消息处理
    handleMessage(data) {
        try {
            const message = JSON.parse(data);
            
            switch (message.type) {
                case 'connection_established':
                    console.log('服务器确认连接:', message.message);
                    break;

                case 'recognition_result':
                    this.displayResult(message.text, message.timestamp, message.speaker_id, message.has_punctuation);
                    break;

                case 'summary_result':
                    this.displaySummary(message.summary, message.timestamp);
                    break;

                case 'meeting_summary_result':
                    this.displayMeetingSummary(message.meeting_summary, message.timestamp);
                    break;

                case 'error':
                    console.error('服务器错误:', message.message);
                    alert('服务器错误: ' + message.message);
                    break;

                case 'pong':
                    console.log('收到心跳响应');
                    break;

                default:
                    console.log('未知消息类型:', message.type);
            }
        } catch (error) {
            console.error('消息解析错误:', error);
        }
    }
    
    // 音频录制
    async startRecording() {
        try {
            // 检查浏览器支持
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                throw new Error('您的浏览器不支持音频录制功能。请使用Chrome、Firefox、Safari等现代浏览器，并确保使用HTTPS协议访问。');
            }

            // 请求麦克风权限
            this.mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: this.sampleRate,
                    channelCount: this.channels,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true
                }
            });
            
            // 创建音频上下文（兼容性处理）
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            if (!AudioContextClass) {
                throw new Error('浏览器不支持Web Audio API');
            }

            this.audioContext = new AudioContextClass({
                sampleRate: this.sampleRate
            });

            // 创建音频源
            const source = this.audioContext.createMediaStreamSource(this.mediaStream);

            // 使用ScriptProcessor（虽然已弃用，但兼容性最好）
            // 注意：在生产环境中建议使用AudioWorklet替代
            const processor = this.audioContext.createScriptProcessor(this.chunkSize, this.channels, this.channels);

            processor.onaudioprocess = (event) => {
                if (this.isRecording && this.isConnected) {
                    const inputBuffer = event.inputBuffer;
                    const audioData = inputBuffer.getChannelData(0); // 获取单声道数据

                    // 转换为Float32Array并发送
                    this.sendAudioData(audioData);
                }
            };

            // 连接音频节点
            source.connect(processor);
            processor.connect(this.audioContext.destination);

            // 存储处理器引用以便后续清理
            this.audioProcessor = processor;
            
            this.isRecording = true;
            this.stats.recordingStartTime = Date.now();
            this.updateStatus('🔴 正在录音...', 'recording');
            this.recordBtn.disabled = true;
            this.stopBtn.disabled = false;
            
            console.log('录音已开始');
            
        } catch (error) {
            console.error('录音启动失败:', error);

            let errorMessage = '录音启动失败: ';

            if (error.name === 'NotAllowedError') {
                errorMessage += '麦克风权限被拒绝。请在浏览器设置中允许麦克风访问权限。';
            } else if (error.name === 'NotFoundError') {
                errorMessage += '未找到麦克风设备。请检查麦克风是否正确连接。';
            } else if (error.name === 'NotSupportedError') {
                errorMessage += '浏览器不支持音频录制。请使用Chrome、Firefox或Safari等现代浏览器。';
            } else if (error.name === 'NotReadableError') {
                errorMessage += '麦克风设备被其他应用占用。请关闭其他使用麦克风的应用。';
            } else if (error.message.includes('HTTPS')) {
                errorMessage += '请使用HTTPS协议访问本页面，或在localhost环境下使用。';
            } else {
                errorMessage += error.message;
            }

            alert(errorMessage);

            // 提供解决方案提示
            console.log('🔧 解决方案提示:');
            console.log('1. 确保使用HTTPS协议或localhost访问');
            console.log('2. 检查浏览器麦克风权限设置');
            console.log('3. 确认麦克风设备正常工作');
            console.log('4. 尝试刷新页面重新授权');
            console.log('5. 使用Chrome、Firefox、Safari等现代浏览器');
        }
    }
    
    stopRecording() {
        this.isRecording = false;

        // 清理音频处理器
        if (this.audioProcessor) {
            this.audioProcessor.disconnect();
            this.audioProcessor = null;
        }

        // 关闭音频上下文
        if (this.audioContext) {
            this.audioContext.close();
            this.audioContext = null;
        }

        // 停止媒体流
        if (this.mediaStream) {
            this.mediaStream.getTracks().forEach(track => track.stop());
            this.mediaStream = null;
        }

        this.updateStatus('🟢 已连接到服务器', 'connected');
        this.recordBtn.disabled = false;
        this.stopBtn.disabled = true;

        console.log('录音已停止');
    }
    
    // 发送音频数据
    sendAudioData(audioData) {
        if (!this.isConnected || !this.websocket) {
            return;
        }
        
        try {
            // 转换为Base64
            const buffer = new ArrayBuffer(audioData.length * 4);
            const view = new Float32Array(buffer);
            view.set(audioData);
            
            const base64Data = this.arrayBufferToBase64(buffer);
            
            const message = {
                type: 'audio_data',
                data: base64Data,
                timestamp: new Date().toISOString()
            };
            
            this.websocket.send(JSON.stringify(message));
            
            // 更新统计
            this.stats.totalDataSize += buffer.byteLength;
            
        } catch (error) {
            console.error('发送音频数据失败:', error);
        }
    }
    
    // 工具函数：ArrayBuffer转Base64
    arrayBufferToBase64(buffer) {
        let binary = '';
        const bytes = new Uint8Array(buffer);
        const len = bytes.byteLength;
        for (let i = 0; i < len; i++) {
            binary += String.fromCharCode(bytes[i]);
        }
        return window.btoa(binary);
    }
    
    // 显示识别结果
    displayResult(text, timestamp, speakerId, hasPunctuation) {
        // 移除"暂无识别结果"提示
        const noResults = this.resultsList.querySelector('.no-results');
        if (noResults) {
            noResults.remove();
        }

        // 创建结果元素
        const resultItem = document.createElement('div');
        resultItem.className = 'result-item';

        // 添加说话人样式
        if (speakerId !== null && speakerId !== undefined) {
            resultItem.classList.add(`speaker-${speakerId + 1}`);
        }

        const timeElement = document.createElement('div');
        timeElement.className = 'result-time';
        timeElement.textContent = new Date(timestamp).toLocaleTimeString();

        // 添加说话人标签
        if (speakerId !== null && speakerId !== undefined) {
            const speakerElement = document.createElement('div');
            speakerElement.className = 'speaker-label';
            speakerElement.textContent = `说话人${speakerId}`;
            resultItem.appendChild(speakerElement);
        }

        const textElement = document.createElement('div');
        textElement.className = 'result-text';
        textElement.textContent = text;

        // 如果有标点预测，添加标识
        if (hasPunctuation) {
            textElement.title = '已添加标点预测';
        }

        resultItem.appendChild(timeElement);
        resultItem.appendChild(textElement);

        // 插入到列表顶部
        this.resultsList.insertBefore(resultItem, this.resultsList.firstChild);

        // 更新统计
        this.stats.resultCount++;
        this.updateStats();

        console.log('识别结果:', text, speakerId ? `(说话人${speakerId})` : '');
    }

    // 显示摘要结果
    displaySummary(summary, timestamp) {
        // 显示摘要区域
        this.summarySection.style.display = 'block';

        // 移除"暂无摘要内容"提示
        const noSummary = this.summaryContent.querySelector('.no-results');
        if (noSummary) {
            noSummary.remove();
        }

        // 创建摘要元素
        const summaryItem = document.createElement('div');
        summaryItem.className = 'summary-item';

        const timeElement = document.createElement('div');
        timeElement.className = 'result-time';
        timeElement.textContent = `生成时间: ${new Date(timestamp).toLocaleString()}`;

        const summaryElement = document.createElement('div');
        summaryElement.className = 'summary-text';
        summaryElement.textContent = summary;

        summaryItem.appendChild(timeElement);
        summaryItem.appendChild(summaryElement);

        // 清空之前的摘要并添加新摘要
        this.summaryContent.innerHTML = '';
        this.summaryContent.appendChild(summaryItem);

        console.log('摘要生成完成:', summary);
    }

    // 显示会议总结结果
    displayMeetingSummary(meetingSummary, timestamp) {
        // 显示会议总结区域
        this.meetingSummarySection.style.display = 'block';

        // 移除"暂无会议总结内容"提示
        const noMeetingSummary = this.meetingSummaryContent.querySelector('.no-results');
        if (noMeetingSummary) {
            noMeetingSummary.remove();
        }

        // 创建会议总结元素
        const meetingSummaryItem = document.createElement('div');
        meetingSummaryItem.className = 'meeting-summary-item';

        const timeElement = document.createElement('div');
        timeElement.className = 'result-time';
        timeElement.textContent = `生成时间: ${new Date(timestamp).toLocaleString()}`;

        const summaryElement = document.createElement('div');
        summaryElement.className = 'meeting-summary-text';
        summaryElement.textContent = meetingSummary;

        meetingSummaryItem.appendChild(timeElement);
        meetingSummaryItem.appendChild(summaryElement);

        // 清空之前的会议总结并添加新总结
        this.meetingSummaryContent.innerHTML = '';
        this.meetingSummaryContent.appendChild(meetingSummaryItem);

        console.log('会议总结生成完成:', meetingSummary);
    }

    // 请求生成摘要
    requestSummary() {
        if (!this.isConnected || !this.websocket) {
            alert('请先连接到服务器');
            return;
        }

        try {
            const message = {
                type: 'request_summary',
                timestamp: new Date().toISOString()
            };

            this.websocket.send(JSON.stringify(message));
            console.log('已请求生成摘要');

            // 临时禁用按钮防止重复请求
            this.summaryBtn.disabled = true;
            this.summaryBtn.textContent = '生成中...';

            setTimeout(() => {
                this.summaryBtn.disabled = false;
                this.summaryBtn.textContent = '生成摘要';
            }, 3000);

        } catch (error) {
            console.error('请求摘要失败:', error);
            alert('请求摘要失败: ' + error.message);
        }
    }

    // 请求生成会议总结
    requestMeetingSummary() {
        if (!this.isConnected || !this.websocket) {
            alert('请先连接到服务器');
            return;
        }

        try {
            const message = {
                type: 'request_meeting_summary',
                timestamp: new Date().toISOString()
            };

            this.websocket.send(JSON.stringify(message));
            console.log('已请求生成会议总结');

            // 临时禁用按钮防止重复请求
            this.meetingSummaryBtn.disabled = true;
            this.meetingSummaryBtn.textContent = '生成中...';

            setTimeout(() => {
                this.meetingSummaryBtn.disabled = false;
                this.meetingSummaryBtn.textContent = '会议总结';
            }, 5000); // 会议总结可能需要更长时间

        } catch (error) {
            console.error('请求会议总结失败:', error);
            alert('请求会议总结失败: ' + error.message);
        }
    }

    // 更新状态显示
    updateStatus(message, className) {
        this.statusElement.textContent = message;
        this.statusElement.className = `status ${className}`;
    }
    
    // 更新统计信息
    updateStats() {
        // 连接时长
        if (this.stats.connectionStartTime) {
            const connectionDuration = Math.floor((Date.now() - this.stats.connectionStartTime) / 1000);
            this.connectionTimeElement.textContent = this.formatTime(connectionDuration);
        }
        
        // 录音时长
        if (this.stats.recordingStartTime && this.isRecording) {
            const recordingDuration = Math.floor((Date.now() - this.stats.recordingStartTime) / 1000);
            this.recordingTimeElement.textContent = this.formatTime(recordingDuration);
        }
        
        // 识别次数
        this.resultCountElement.textContent = this.stats.resultCount;
        
        // 数据传输量
        const dataSizeKB = Math.round(this.stats.totalDataSize / 1024);
        this.dataSizeElement.textContent = `${dataSizeKB} KB`;
    }
    
    // 格式化时间
    formatTime(seconds) {
        const minutes = Math.floor(seconds / 60);
        const remainingSeconds = seconds % 60;
        return `${minutes.toString().padStart(2, '0')}:${remainingSeconds.toString().padStart(2, '0')}`;
    }
    
    // 启动统计定时器
    startStatsTimer() {
        this.statsTimer = setInterval(() => {
            this.updateStats();
        }, 1000);
    }
    
    // 清空结果
    clearResults() {
        this.resultsList.innerHTML = '<div class="no-results">暂无识别结果</div>';
        this.stats.resultCount = 0;
        this.updateStats();
    }

    // 清空摘要
    clearSummary() {
        this.summaryContent.innerHTML = '<div class="no-results">暂无摘要内容</div>';
        this.summarySection.style.display = 'none';
    }

    // 清空会议总结
    clearMeetingSummary() {
        this.meetingSummaryContent.innerHTML = '<div class="no-results">暂无会议总结内容</div>';
        this.meetingSummarySection.style.display = 'none';
    }
}

// 全局实例
let asrClient = null;

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', () => {
    asrClient = new ASRClient();
});

// 全局函数
function toggleConnection() {
    if (!asrClient.isConnected) {
        asrClient.connect();
    } else {
        asrClient.disconnect();
    }
}

function toggleRecording() {
    if (!asrClient.isRecording) {
        asrClient.startRecording();
    }
}

function stopRecording() {
    asrClient.stopRecording();
}

function clearResults() {
    asrClient.clearResults();
}

function requestSummary() {
    asrClient.requestSummary();
}

function requestMeetingSummary() {
    asrClient.requestMeetingSummary();
}

function clearSummary() {
    asrClient.clearSummary();
}

function clearMeetingSummary() {
    asrClient.clearMeetingSummary();
}
