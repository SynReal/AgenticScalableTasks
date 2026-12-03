/* Local assets and publication switches. Null = do not offer a link or player. */
window.RESEARCH = {
  overview: { src:'assets/research/task-generation-1080p60.mp4', fallback:'assets/research/task-generation-720p30.mp4', poster:'assets/research/task-generation-poster.jpg', captions:null },
  recordings: [
    {title:'Place a peach in the sink',tab:'Place in sink',src:'assets/tracks/PickPlaceCounterToSink.mp4',poster:'assets/research/peach.webp',trace:{task:'PickPlaceCounterToSink',file:'data/PickPlaceCounterToSink.joints.json',videoSha256:'a7b68e2b159ddb88ad446d0aa7b753f88c59ffe232b879ba0783ca77d753aa84'}},
    {title:'Turn the toaster oven knob',tab:'Turn oven knob',src:'assets/tracks/AdjustToasterOvenTemperature.mp4',poster:'assets/research/knob.webp',trace:{task:'AdjustToasterOvenTemperature',file:'data/AdjustToasterOvenTemperature.joints.json',videoSha256:'8ff18180aea1c74ed551d711babecf78f7fbb953bb256db3cf9a1df12341aea5'}},
    {title:'Close the dishwasher door',tab:'Close dishwasher',src:'assets/tracks/CloseDishwasher.mp4',poster:'assets/research/door.webp',trace:{task:'CloseDishwasher',file:'data/CloseDishwasher.joints.json',videoSha256:'b643a30bb89d1ad20809d597128cf2a5faf1ac6305056727dd0f02c2994a0e73'}},
    {title:'Arrange the vegetables',tab:'Arrange vegetables',src:'assets/tracks/ArrangeVegetables.mp4',poster:'assets/research/arrange.webp',trace:{task:'ArrangeVegetables',file:'data/ArrangeVegetables.joints.json',videoSha256:'fcae54042d3f8035915f911ac66e54bb2ae39fc38390a778a47014c69d6457ea'}}
  ],
  resources:[
    {id:'paper',name:'Manuscript PDF',url:'assets/research/AgenticTask.pdf'},
    {name:'Kitchen-50 on Hugging Face',shortName:'Hugging Face',url:'https://huggingface.co/datasets/jimmy-zhou/AgenticTask-Kitchen-50'},
    {name:'Synreal World Platform',shortName:'Synreal World',url:null},
    {name:'GitHub Pages',url:'#top'}
  ]
};
