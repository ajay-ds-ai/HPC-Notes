Here are all the instructions, policies, and discussions regarding GPU access, cloud rentals, credits, and hardware requirements for the High-Performance Computing (HPC) end-semester project extracted across the provided transcripts:

  

### Summary of Core Policies on GPU Rental & Hardware

- **No Reimbursement or Cloud Credits Provided:** While Professor Shiva initially mentioned in Week 1 that the course team would try to figure out a mechanism to provide GPU or cluster access for assessed work, the course coordinator (Kirti from Great Learning) later confirmed that **no reimbursements or cloud credits** will be provided for infrastructure spending on the HPC project. If you rent cloud GPUs/nodes, it is at your own expense.
    
      
    
- **Alternative to Renting GPUs (Local Simulation):** You do not strictly need to rent expensive multi-GPU cloud servers to fulfill the project requirements. The faculty emphasized that the course is looking for a **technology demonstration** rather than market-level production performance. You can hook up 3–4 personal laptops (if working in a group) or spin up 4 Virtual Machines (VMs) / multi-core processes on a single laptop to demonstrate distributed/parallel concepts.
    
      
    
- **Free/Paid Colab & Specific Hardware:** For general exercises, free Google Colab is sufficient. For CUDA-specific programming, an NVIDIA GPU is required. If you do pay to rent cloud GPUs for your project, simply running an off-the-shelf model (e.g., Llama 70B) or relying on default PyTorch abstractions will not suffice—you must demonstrate concrete parallelization, optimization, or scaling studies to justify the project scope.
    
      
    

### Chronological Breakdown & Citations by Session

#### 1. Week 1, Session 1 (`week1_session1_transcript.md`)

- **00:26:53.990 – 00:27:19.419 | Initial Promise of GPU Access & Free Colab**
    
      
    - **Discussion:** Professor Shiva states that if there is a requirement for GPU access for assessed work (the end-sem project), the faculty will create a mechanism to provide it. For most regular exercises, a free Google Colab environment is sufficient.
        
          
        
- **00:27:20.420 – 00:27:59.800 | Using Single-Board Computers vs. NVIDIA GPUs**
    
      
    - **Discussion:** Student Suraj Iyer asks if a Radxa ROCK 5C Lite single-board computer with an inbuilt GPU can be used. Professor Shiva notes that while it can be used without issue, it won't yield much performance benefit, and for the CUDA portions of the course, an NVIDIA-specific GPU is required (reiterating they would figure out a way to get access).
        
          
        
- **00:28:30.800 – 00:28:57.780 | Apple Silicon (Mac Metal / MPS)**
    
      
    - **Discussion:** Student Kushal Ghosh asks about using Metal (MPS) on Mac. Professor Shiva confirms students can use Metal on Mac, and that OpenMP and MPI run cleanly on macOS.
        
          
        
- **00:35:10.310 – 00:35:36.569 | Accessing IIT Bombay Hardware for Project**
    
      
    - **Discussion:** Student Himanshu Baruah asks if students will get support for accessing hardware at IIT Bombay for their project. Professor Shiva replies that if specific hardware is needed for a project, they can discuss the requirements as part of the project scope.
        
          
        
- **00:36:41.630 – 00:37:35.380 | Fulfilling Distributed System Requirements Without Cloud Rental**
    
      
    - **Discussion:** Student Puru Dewan asks how students will fulfill system requirements for projects revolving around parallelism across multiple servers. Professor Shiva clarifies that groups can hook up 3 or 4 personal laptops together, or an individual can create 4 virtual machines (VMs) inside a single laptop. He stresses that **only a technology demonstration is required**, not market-level performance.
        
          
        
- **00:43:25.650 – 00:43:36.250 | Cluster-Scale Resources**
    
      
    - **Discussion:** Professor Shiva mentions that all course demonstrations are designed to run on a laptop, and if students want to do something at cluster scale, the faculty will figure out how to provide resources at a later time.
        
          
        

#### 2. Week 1, Session 2 (`week1_session2_transcript.md`)

- **00:26:00.540 – 00:26:21.820 | Using Paid Google Colab**
    
      
    - **Discussion:** Student Ashish Trivedi mentions that in the previous semester's project, students used a paid version of Google Colab to access faster infrastructure. Professor Shiva notes that paid Colab simply provisions better/faster underlying hardware.
        
          
        

#### 3. Week 1, TA Session (`week1_ta_session.md`)

- **00:43:26.320 – 00:43:55.320 | Inquiry Regarding GPU Credits**
    
      
    - **Discussion:** Student Kushal Ghosh asks TA Dr. Mandar Gurav about the "credits" Professor Shiva mentioned in class, asking whether they are for GPU access or AI agent credits. Dr. Mandar advises raising a support ticket so he can check with the professor.
        
          
        
- **01:04:52.280 – 01:10:40.810 | Paying to Rent Cloud GPU Nodes & Project Complexity Requirements**
    
      
    - **Discussion:** Kushal Ghosh proposes a project on multi-GPU LLM inference or a multi-node distributed GPU system (comparing 1, 2, and 4 GPUs with NCCL/MPI). When Dr. Mandar asks if he has that hardware setup available, Kushal states, _"I'll have to pay, and get nodes"_.
        
          
        
    - **Instruction:** Dr. Mandar cautions that if you rent cloud GPUs, simply downloading and running a model like Llama 70B or using out-of-the-box PyTorch abstractions is **not sufficient** for an HPC course project. You must perform actual parallelization, low-level optimization, or a rigorous scaling study that justifies the 10–12 weeks of project effort.
        
          
        

#### 4. Week 11 TA Session (`week11_ta_session.md`) & Week 12, Session 19 (`week12_session19_transcript.md`)

_(Note: Both transcript files contain the exact same session recording.)_

  

- **00:14:37.310 – 00:15:01.200 | Official Confirmation: No Reimbursement or Credits for GPU Rental**
    
      
    - **Discussion:** Student Terence Thomas Dsouza asks Kirti (Great Learning coordinator): _"And Kirti, the other thing is, on the infrastructure spending part, right? Like, how... will it be reimbursed, or we are getting credits?"_
        
          
        
    - **Instruction:** Kirti explicitly confirms: _"No, I think for HPC project, you are not getting anything. Like, I have asked this question earlier, but you'll not be getting any reimbursement for HPC project."_
        
          
        
- **01:04:39.650 – 01:05:12.460 | Running Multi-Core Locally vs. Spinning Up Machines**
    
      
    - **Discussion:** The instructor encourages students to run their scaling and MPI experiments either locally on a multi-core laptop or by spinning up external machines if they are able to pull those resources themselves.