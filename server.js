const express = require('express');
const cors = require('cors');
const bodyParser = require('body-parser');
const CryptoJS = require('crypto-js');
const crypto = require('crypto'); 
const fs = require('fs');

const app = express();
const PORT = 3001;

// Middleware
app.use(cors());
app.use(bodyParser.json({ limit: '50mb' }));

// Federated Learning State Variables
let collectedWeights = [];
let pendingResponses = []; // Holds the connections open for the loop
const REQUIRED_HOSPITALS = 2; 
const SECRET_KEY = CryptoJS.enc.Utf8.parse('MySuperSecretKey');

// ==========================================
// 🚀 THE BLOCKCHAIN LEDGER SYSTEM
// ==========================================
class Block {
    constructor(index, timestamp, data, previousHash = '') {
        this.index = index;
        this.timestamp = timestamp;
        this.data = data; 
        this.previousHash = previousHash;
        this.hash = this.calculateHash();
    }

    calculateHash() {
        return crypto.createHash('sha256').update(this.index + this.previousHash + this.timestamp + JSON.stringify(this.data)).digest('hex');
    }
}

class Blockchain {
    constructor() {
        this.chain = [this.createGenesisBlock()];
    }

    createGenesisBlock() {
        return new Block(0, new Date().toISOString(), "Genesis Block: Network Initialized", "0");
    }

    getLatestBlock() {
        return this.chain[this.chain.length - 1];
    }

    addBlock(newBlock) {
        newBlock.previousHash = this.getLatestBlock().hash;
        newBlock.hash = newBlock.calculateHash();
        this.chain.push(newBlock);
        
        // Writes the block to your JSON file
        fs.writeFileSync('federated_ledger.json', JSON.stringify(this.chain, null, 4));
    }
}

// Initialize the blockchain when the server starts
const federatedLedger = new Blockchain();
console.log("📜 Blockchain Ledger Initialized.");

// ==========================================
// 🧮 THE FEDERATED AVERAGING LOGIC
// ==========================================
function averageNestedArrays(arrays) {
    if (!Array.isArray(arrays[0])) {
        const sum = arrays.reduce((acc, val) => acc + val, 0);
        return sum / arrays.length;
    }
    const length = arrays[0].length;
    const result = [];
    for (let i = 0; i < length; i++) {
        const subArrays = arrays.map(arr => arr[i]);
        result.push(averageNestedArrays(subArrays));
    }
    return result;
}

// ==========================================
// 📥 ROUTES
// ==========================================

// 1. The Machine Learning Route (For Python)
app.post('/api/submit-weights', (req, res) => {
    const { hospital_id, iv, ciphertext } = req.body;
    
    try {
        // Unlock the AES payload sent by the Python scripts
        const parsedIv = CryptoJS.enc.Base64.parse(iv);
        const decrypted = CryptoJS.AES.decrypt(ciphertext, SECRET_KEY, {
            iv: parsedIv,
            mode: CryptoJS.mode.CBC,
            padding: CryptoJS.pad.Pkcs7
        });
        
        const decryptedString = decrypted.toString(CryptoJS.enc.Utf8);
        const hospitalWeights = JSON.parse(decryptedString);

        collectedWeights.push({ id: hospital_id, weights: hospitalWeights });
        pendingResponses.push(res); // Hold the connection open!
        
        console.log(`\n🔒 Payload decrypted for ${hospital_id}. Total waiting: ${collectedWeights.length}/${REQUIRED_HOSPITALS}`);

        if (collectedWeights.length === REQUIRED_HOSPITALS) {
            console.log("🔄 Threshold met. Initiating Federated Averaging...");
            
            const weightsOnly = collectedWeights.map(h => h.weights);
            const globalModelWeights = averageNestedArrays(weightsOnly);
            
            // --- RECORD TRANSACTION TO BLOCKCHAIN ---
            const trainingRecord = {
                event: "Global Model Update",
                participants: collectedWeights.map(h => h.id),
                model_hash: crypto.createHash('sha256').update(JSON.stringify(globalModelWeights)).digest('hex')
            };

            const newBlock = new Block(
                federatedLedger.chain.length, 
                new Date().toISOString(), 
                trainingRecord
            );
            
            federatedLedger.addBlock(newBlock);
            console.log(`⛓️  Block #${newBlock.index} securely written to federated_ledger.json!`);
            // ----------------------------------------
            
            // Send the new global weights back to ALL waiting hospitals
            pendingResponses.forEach(response => {
                response.json({ 
                    message: "Global model updated securely!", 
                    global_weights: globalModelWeights 
                });
            });

            // Reset for the next round
            collectedWeights = []; 
            pendingResponses = [];
        }

    } catch (error) {
        console.error("❌ Decryption failed! Data tampering detected.", error);
        return res.status(403).json({ error: "Invalid encrypted payload." });
    }
});

// 2. The Dashboard Route (For React)
app.get('/api/ledger', (req, res) => {
    try {
        // Read the blockchain file and send it to the frontend
        const ledgerData = fs.readFileSync('federated_ledger.json', 'utf8');
        res.json(JSON.parse(ledgerData));
    } catch (error) {
        res.status(500).json({ message: "Ledger file not found yet. Run a training round!" });
    }
});

// Start the server
app.listen(PORT, () => {
    console.log(`Secure Aggregator API listening on http://localhost:${PORT}`);
});